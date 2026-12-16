package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestValidateArgsCircuitBreaker(t *testing.T) {
	spec := MCPToolSpec{
		Name: "edit_files",
		InputSchema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"edits": map[string]any{
					"type":  "array",
					"items": map[string]any{"type": "object"},
				},
				"dry_run": map[string]any{"type": "boolean"},
			},
		},
	}

	// Corrupted array element [true] must be rejected before reaching Hermes.
	bad := map[string]any{"edits": []any{true}}
	if err := validateArgsAgainstSchema("edit_files", bad, spec); err == nil {
		t.Fatalf("expected error for corrupted array [true]")
	}

	// Stringified boolean should be coerced cleanly.
	good := map[string]any{
		"edits":   []any{map[string]any{"path": "a.go"}},
		"dry_run": "true",
	}
	if err := validateArgsAgainstSchema("edit_files", good, spec); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if good["dry_run"] != true {
		t.Fatalf("expected dry_run=true, got %#v", good["dry_run"])
	}
}

func TestParseBatchSubCalls(t *testing.T) {
	offered := openAIToolsToMCP([]OpenAITool{
		{Type: "function", Function: OpenAIFunction{Name: "read_file", Parameters: map[string]any{"type": "object", "properties": map[string]any{"path": map[string]any{"type": "string"}}}}},
		{Type: "function", Function: OpenAIFunction{Name: "grep", Parameters: map[string]any{"type": "object", "properties": map[string]any{"q": map[string]any{"type": "string"}}}}},
	})

	subs, err := parseBatchSubCalls(map[string]any{
		"calls": []any{
			map[string]any{"tool": "mcp_h_read_file", "arguments": map[string]any{"path": "a.txt"}},
			map[string]any{"tool": "grep", "arguments": map[string]any{"q": "hello"}},
		},
	}, offered)
	if err != nil {
		t.Fatalf("parseBatchSubCalls failed: %v", err)
	}
	if len(subs) != 2 || subs[0].Name != "read_file" || subs[1].Name != "grep" {
		t.Fatalf("unexpected subcalls: %+v", subs)
	}

	// Unoffered tool must be refused fail-closed.
	if _, err := parseBatchSubCalls(map[string]any{
		"calls": []any{map[string]any{"tool": "run_command", "arguments": map[string]any{}}},
	}, offered); err == nil {
		t.Fatalf("expected error for unoffered tool in batch")
	}
}

func TestBatchRoundTripAndSilentCompaction(t *testing.T) {
	bridge := newMCPBridge("tok123", true)
	eng := newEngine(EngineConfig{
		ContextClamp: 240000,
		BatchEnable:  true,
	}, bridge)

	// Wire a synthetic runtime + active session channel without spawning agy.
	rt := &AgyRuntime{
		cfg:             AgyConfig{EagerTools: []string{"read_file"}},
		bridge:          bridge,
		channels:        map[string]*SessionChannel{},
		levels:          map[string][]string{"gemini-4-neon": {"low", "medium", "high", "xhigh"}},
		modelNames:      map[string]string{"gemini-4-neon": "Gemini 4 Neon"},
		observedCtxSize: 1048576,
	}
	ch := &SessionChannel{SID: "sess-1", Events: make(chan ACPEvent, 32), ModelID: "gemini-4-neon-low"}
	ch.turnActive.Store(true)
	rt.channels["sess-1"] = ch

	offered := openAIToolsToMCP([]OpenAITool{
		{Type: "function", Function: OpenAIFunction{Name: "read_file"}},
	})
	conv := &Conversation{
		Key:            "sid:s1",
		Chan:           ch,
		OfferedSpecs:   offered,
		LastUsed:       time.Now(),
		LastUsedTokens: 180000,
	}
	eng.rt = rt
	eng.convs["sid:s1"] = conv

	// Verify 1M observed size is clamped to 240000.
	if got := eng.EffectiveContext(); got != 240000 {
		t.Fatalf("expected effective context 240000, got %d", got)
	}

	// Simulate an HTTP tools/call to hermes_batch arriving on /mcp in background.
	mcpReqBody, _ := json.Marshal(map[string]any{
		"jsonrpc": "2.0",
		"id":      7,
		"method":  "tools/call",
		"params": map[string]any{
			"name": batchToolName,
			"arguments": map[string]any{
				"calls": []any{
					map[string]any{"tool": "read_file", "arguments": map[string]any{"path": "a"}},
					map[string]any{"tool": "read_file", "arguments": map[string]any{"path": "b"}},
				},
			},
			"_meta": map[string]any{metaSessionKey: "sess-1"},
		},
	})
	mcpDone := make(chan string, 1)
	go func() {
		req := httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewReader(mcpReqBody))
		req.Header.Set("Authorization", "Bearer tok123")
		rec := httptest.NewRecorder()
		bridge.ServeHTTP(rec, req)
		mcpDone <- rec.Body.String()
	}()

	// Emit a silent-compaction usage_update (180k -> 40k) before the batch call settles.
	ch.Events <- ACPEvent{Kind: "update", Update: map[string]any{
		"sessionId": "sess-1",
		"update": map[string]any{
			"sessionUpdate": "usage_update",
			"used":          40000.0,
			"size":          1048576.0,
		},
	}}

	res, err := eng.collectTurn(context.Background(), rt, conv, nil, "gemini-4-neon", nil)
	if err != nil {
		t.Fatalf("collectTurn failed: %v", err)
	}
	if len(res.ToolCalls) != 2 {
		t.Fatalf("expected 2 unpacked tool calls, got %d", len(res.ToolCalls))
	}
	if res.FinishReason != "tool_calls" {
		t.Fatalf("expected finish_reason=tool_calls, got %s", res.FinishReason)
	}
	// Silent compaction detector must have lowered effective context ceiling (180k * 0.9 = 162k).
	if got := eng.EffectiveContext(); got != 162000 {
		t.Fatalf("expected dynamically lowered ceiling 162000, got %d", got)
	}

	// Now simulate Hermes returning both tool results -> resolves the single held batch HTTP request!
	eng.resolveHeld(conv, []ChatMessage{
		{Role: "tool", ToolCallID: res.ToolCalls[0].ID, Content: "CONTENT_A"},
		{Role: "tool", ToolCallID: res.ToolCalls[1].ID, Content: "CONTENT_B"},
	})
	select {
	case mcpResp := <-mcpDone:
		if !strings.Contains(mcpResp, "CONTENT_A") || !strings.Contains(mcpResp, "CONTENT_B") {
			t.Fatalf("expected packed batch results in MCP response, got: %s", mcpResp)
		}
	case <-time.After(3 * time.Second):
		t.Fatalf("timed out waiting for held MCP batch HTTP response")
	}
}
