package main

import (
	"crypto/rand"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
)

const (
	serverName        = "h"
	toolPrefix        = "mcp_" + serverName + "_"
	batchToolName     = "hermes_batch"
	maxMCPOutputBytes = 200 * 1024 // safely under mcpMaxOutputBytes (256 KiB) to prevent agy file spill
)

// SubCall is a single Hermes tool invocation (1 per direct call, N per hermes_batch).
type SubCall struct {
	ID        string
	Name      string
	Arguments map[string]any
}

type mcpAnswer struct {
	Text    string
	IsError bool
}

// HeldCall represents one parked MCP tools/call waiting for Hermes to execute
// its SubCall(s) and return role:"tool" results.
type HeldCall struct {
	SessionID  string
	MCPName    string
	IsBatch    bool
	SubCalls   []SubCall
	answerCh   chan mcpAnswer
	cancelCh   chan struct{}
	once       sync.Once
	cancelled  atomic.Bool
}

func newHeldCall(sessionID, mcpName string, isBatch bool, subs []SubCall) *HeldCall {
	return &HeldCall{
		SessionID: sessionID,
		MCPName:   mcpName,
		IsBatch:   isBatch,
		SubCalls:  subs,
		answerCh:  make(chan mcpAnswer, 1),
		cancelCh:  make(chan struct{}),
	}
}

func (h *HeldCall) Answer(text string, isError bool) bool {
	if len(text) > maxMCPOutputBytes {
		dropped := len(text) - maxMCPOutputBytes
		text = text[:maxMCPOutputBytes] + fmt.Sprintf("\n\n[agy-hermes: truncated %d bytes to stay inline]", dropped)
	}
	sent := false
	h.once.Do(func() {
		h.answerCh <- mcpAnswer{Text: text, IsError: isError}
		sent = true
	})
	return sent
}

func (h *HeldCall) MarkCancelled() {
	h.cancelled.Store(true)
	select {
	case <-h.cancelCh:
	default:
		close(h.cancelCh)
	}
}

func (h *HeldCall) IsCancelled() bool {
	return h.cancelled.Load()
}

func randHex(nBytes int) string {
	b := make([]byte, nBytes)
	_, _ = rand.Read(b)
	return hex.EncodeToString(b)
}

// OpenAITool mirrors the OpenAI function tool declaration Hermes sends.
type OpenAITool struct {
	Type     string         `json:"type"`
	Function OpenAIFunction `json:"function"`
}

type OpenAIFunction struct {
	Name        string         `json:"name"`
	Description string         `json:"description,omitempty"`
	Parameters  map[string]any `json:"parameters,omitempty"`
}

// MCPToolSpec is the MCP tools/list item format.
type MCPToolSpec struct {
	Name        string         `json:"name"`
	Description string         `json:"description,omitempty"`
	InputSchema map[string]any `json:"inputSchema"`
}

func openAIToolsToMCP(tools []OpenAITool) map[string]MCPToolSpec {
	out := make(map[string]MCPToolSpec, len(tools))
	for _, t := range tools {
		name := strings.TrimSpace(t.Function.Name)
		if name == "" || name == batchToolName {
			continue
		}
		schema := sanitizeSchema(t.Function.Parameters)
		out[name] = MCPToolSpec{
			Name:        name,
			Description: t.Function.Description,
			InputSchema: schema,
		}
	}
	return out
}

func sanitizeSchema(raw map[string]any) map[string]any {
	if raw == nil {
		return map[string]any{"type": "object", "properties": map[string]any{}}
	}
	cp := make(map[string]any, len(raw)+2)
	for k, v := range raw {
		cp[k] = v
	}
	if _, ok := cp["type"]; !ok {
		cp["type"] = "object"
	}
	if props, ok := cp["properties"]; !ok || props == nil {
		cp["properties"] = map[string]any{}
	}
	return cp
}

func batchToolSpec() MCPToolSpec {
	return MCPToolSpec{
		Name: batchToolName,
		Description: "Execute 2 or more independent Hermes tool calls in one batched step. " +
			"Each item in 'calls' must specify 'tool' (exact Hermes tool name) and 'arguments' (JSON object matching that tool's parameters). " +
			"Use this whenever you need multiple reads, searches, or independent tool calls at once.",
		InputSchema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"calls": map[string]any{
					"type": "array",
					"items": map[string]any{
						"type": "object",
						"properties": map[string]any{
							"tool":      map[string]any{"type": "string", "description": "Exact Hermes tool name"},
							"arguments": map[string]any{"type": "object", "description": "Tool arguments object"},
						},
						"required": []string{"tool", "arguments"},
					},
				},
			},
			"required": []string{"calls"},
		},
	}
}

// MCPBridge serves Streamable-HTTP MCP on /mcp for agy acp.
// tools/call requests are parked (held open) until Hermes executes the tool(s) and supplies results.
type MCPBridge struct {
	token       string
	batchEnable bool

	mu         sync.RWMutex
	eagerSet   map[string]bool
	offered    map[string]MCPToolSpec
	listCount  int
	listCh     chan struct{} // closed on first tools/list
	listOnce   sync.Once

	// onCall validates & routes an incoming tools/call to the active SessionChannel.
	// Returning an error rejects the call immediately without parking.
	onCall func(sessionID, name string, args map[string]any) (*HeldCall, error)
}

func newMCPBridge(token string, batchEnable bool) *MCPBridge {
	return &MCPBridge{
		token:       token,
		batchEnable: batchEnable,
		eagerSet:    map[string]bool{},
		offered:     map[string]MCPToolSpec{},
		listCh:      make(chan struct{}),
	}
}

func (b *MCPBridge) SetEager(names []string) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.eagerSet = make(map[string]bool, len(names)+1)
	for _, n := range names {
		b.eagerSet[n] = true
	}
	if b.batchEnable {
		b.eagerSet[batchToolName] = true
	}
}

func (b *MCPBridge) Offer(specs map[string]MCPToolSpec) {
	b.mu.Lock()
	defer b.mu.Unlock()
	for k, v := range specs {
		b.offered[k] = v
	}
}

func (b *MCPBridge) ResetListWait() {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.listCh = make(chan struct{})
	b.listOnce = sync.Once{}
}

func (b *MCPBridge) ListedChan() <-chan struct{} {
	b.mu.RLock()
	defer b.mu.RUnlock()
	return b.listCh
}

func (b *MCPBridge) listTools() []MCPToolSpec {
	b.mu.RLock()
	defer b.mu.RUnlock()
	out := make([]MCPToolSpec, 0, len(b.offered)+1)
	if b.batchEnable && b.eagerSet[batchToolName] {
		out = append(out, batchToolSpec())
	}
	for name, spec := range b.offered {
		if b.eagerSet[name] {
			out = append(out, spec)
		}
	}
	return out
}

func (b *MCPBridge) authOK(r *http.Request) bool {
	got := strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ")
	return len(got) > 0 && subtle.ConstantTimeCompare([]byte(got), []byte(b.token)) == 1
}

func (b *MCPBridge) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if !b.authOK(r) {
		http.Error(w, "unauthorized", http.StatusUnauthorized)
		return
	}
	if r.Method != http.MethodPost {
		w.WriteHeader(http.StatusMethodNotAllowed)
		return
	}
	body, err := io.ReadAll(io.LimitReader(r.Body, 16<<20))
	if err != nil {
		http.Error(w, "bad body", http.StatusBadRequest)
		return
	}
	var req struct {
		JSONRPC string          `json:"jsonrpc"`
		ID      json.RawMessage `json:"id"`
		Method  string          `json:"method"`
		Params  json.RawMessage `json:"params"`
	}
	if err := json.Unmarshal(body, &req); err != nil {
		writeMCPJSON(w, map[string]any{
			"jsonrpc": "2.0",
			"id":      nil,
			"error":   map[string]any{"code": -32700, "message": "parse error"},
		})
		return
	}
	// Notification (no id)
	if len(req.ID) == 0 || string(req.ID) == "null" {
		w.WriteHeader(http.StatusAccepted)
		return
	}

	switch req.Method {
	case "initialize":
		var p struct {
			ProtocolVersion string `json:"protocolVersion"`
		}
		_ = json.Unmarshal(req.Params, &p)
		pv := p.ProtocolVersion
		if pv == "" {
			pv = "2025-06-18"
		}
		writeMCPResult(w, req.ID, map[string]any{
			"protocolVersion": pv,
			"capabilities":    map[string]any{"tools": map[string]any{"listChanged": true}},
			"serverInfo":      map[string]any{"name": "agy-hermes", "version": appVersion},
		})
	case "tools/list":
		tools := b.listTools()
		writeMCPResult(w, req.ID, map[string]any{"tools": tools})
		b.mu.Lock()
		b.listCount++
		b.listOnce.Do(func() { close(b.listCh) })
		b.mu.Unlock()
	case "ping", "server/discover":
		writeMCPResult(w, req.ID, map[string]any{})
	case "tools/call":
		b.handleToolCall(w, r, req.ID, req.Params)
	default:
		writeMCPError(w, req.ID, -32601, fmt.Sprintf("method %s not supported", req.Method))
	}
}

func (b *MCPBridge) handleToolCall(w http.ResponseWriter, r *http.Request, id json.RawMessage, rawParams json.RawMessage) {
	var p struct {
		Name      string         `json:"name"`
		Arguments map[string]any `json:"arguments"`
		Meta      map[string]any `json:"_meta"`
	}
	if err := json.Unmarshal(rawParams, &p); err != nil {
		writeMCPToolResult(w, id, fmt.Sprintf("agy-hermes: invalid tools/call params: %v", err), true)
		return
	}
	if p.Arguments == nil {
		p.Arguments = map[string]any{}
	}
	sid, _ := p.Meta[metaSessionKey].(string)
	if b.onCall == nil {
		writeMCPToolResult(w, id, "agy-hermes: bridge not attached", true)
		return
	}
	held, err := b.onCall(sid, p.Name, p.Arguments)
	if err != nil {
		writeMCPToolResult(w, id, err.Error(), true)
		return
	}
	// Park this HTTP handler until Hermes answers or agy cancels/disconnects.
	select {
	case ans := <-held.answerCh:
		writeMCPToolResult(w, id, ans.Text, ans.IsError)
	case <-held.cancelCh:
		writeMCPToolResult(w, id, "agy-hermes: tool call cancelled", true)
	case <-r.Context().Done():
		held.MarkCancelled()
		log.Printf("agy-hermes mcp: tools/call %s cancelled by client disconnect", p.Name)
	}
}

func writeMCPResult(w http.ResponseWriter, id json.RawMessage, result any) {
	writeMCPJSON(w, map[string]any{
		"jsonrpc": "2.0",
		"id":      id,
		"result":  result,
	})
}

func writeMCPError(w http.ResponseWriter, id json.RawMessage, code int, msg string) {
	writeMCPJSON(w, map[string]any{
		"jsonrpc": "2.0",
		"id":      id,
		"error":   map[string]any{"code": code, "message": msg},
	})
}

func writeMCPToolResult(w http.ResponseWriter, id json.RawMessage, text string, isError bool) {
	writeMCPResult(w, id, map[string]any{
		"content": []map[string]any{{"type": "text", "text": text}},
		"isError": isError,
	})
}

func writeMCPJSON(w http.ResponseWriter, v any) {
	data, err := json.Marshal(v)
	if err != nil {
		http.Error(w, "marshal error", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write(data)
}

// validateArgsAgainstSchema is a lightweight circuit-breaker catching agy's known
// serialization corruption (e.g. array-of-objects collapsed to [true]/[null] or
// stringified "true"/"false"/"null" literals where non-strings are required).
func validateArgsAgainstSchema(toolName string, args map[string]any, spec MCPToolSpec) error {
	props, _ := spec.InputSchema["properties"].(map[string]any)
	if props == nil {
		return nil
	}
	for k, v := range args {
		rawProp, ok := props[k].(map[string]any)
		if !ok {
			continue
		}
		wantType, _ := rawProp["type"].(string)
		switch wantType {
		case "array":
			arr, ok := v.([]any)
			if !ok {
				return fmt.Errorf("agy-hermes: argument %q of %s must be an array (got %T)", k, toolName, v)
			}
			if items, ok := rawProp["items"].(map[string]any); ok && items["type"] == "object" {
				for i, elem := range arr {
					if _, isObj := elem.(map[string]any); !isObj {
						return fmt.Errorf("agy-hermes: corrupted array element %s.%s[%d] (expected object, got %T); retry with valid JSON objects", toolName, k, i, elem)
					}
				}
			}
		case "object":
			if v != nil {
				if _, ok := v.(map[string]any); !ok {
					return fmt.Errorf("agy-hermes: argument %q of %s must be an object (got %T)", k, toolName, v)
				}
			}
		case "boolean":
			if s, isStr := v.(string); isStr && (s == "true" || s == "false") {
				args[k] = (s == "true")
			}
		}
	}
	return nil
}

// parseBatchSubCalls validates and expands a hermes_batch call into individual SubCalls.
func parseBatchSubCalls(args map[string]any, offered map[string]MCPToolSpec) ([]SubCall, error) {
	rawCalls, ok := args["calls"].([]any)
	if !ok || len(rawCalls) == 0 {
		return nil, fmt.Errorf("agy-hermes: hermes_batch requires a non-empty 'calls' array of {tool, arguments}")
	}
	subs := make([]SubCall, 0, len(rawCalls))
	for i, item := range rawCalls {
		m, ok := item.(map[string]any)
		if !ok {
			return nil, fmt.Errorf("agy-hermes: hermes_batch.calls[%d] must be an object (got %T)", i, item)
		}
		name, _ := m["tool"].(string)
		name = strings.TrimSpace(name)
		name = strings.TrimPrefix(name, toolPrefix)
		if name == "" || name == batchToolName {
			return nil, fmt.Errorf("agy-hermes: hermes_batch.calls[%d] has invalid tool name %q", i, name)
		}
		spec, exists := offered[name]
		if !exists {
			return nil, fmt.Errorf("agy-hermes: tool %q in hermes_batch.calls[%d] is not available in this turn", name, i)
		}
		subArgs, ok := m["arguments"].(map[string]any)
		if !ok {
			if m["arguments"] == nil {
				subArgs = map[string]any{}
			} else {
				return nil, fmt.Errorf("agy-hermes: hermes_batch.calls[%d].arguments must be an object", i)
			}
		}
		if err := validateArgsAgainstSchema(name, subArgs, spec); err != nil {
			return nil, err
		}
		subs = append(subs, SubCall{
			ID:        "call_" + randHex(8),
			Name:      name,
			Arguments: subArgs,
		})
	}
	return subs, nil
}
