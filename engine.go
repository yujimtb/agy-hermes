package main

import (
	"context"
	"crypto/sha1"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	defaultContextClamp = 240000 // safely below agy's hardcoded 256K auto-compaction clamp (#1432)
	maxConversations    = 24
	heldIdleTimeout     = 6 * time.Hour
	abandonedCallText   = "agy-hermes: conversation abandoned or cancelled"
	droppedCallText     = "agy-hermes: Hermes did not execute this call (dropped or over limit); do not retry unchanged"
)

// ContextOverflowError triggers Hermes's native get_context_length_from_provider_error auto-compression.
type ContextOverflowError struct {
	Limit   int
	Message string
}

func (e *ContextOverflowError) Error() string {
	return fmt.Sprintf("This model's maximum context length is %d tokens. %s", e.Limit, e.Message)
}

type ChatMessage struct {
	Role       string          `json:"role"`
	Content    any             `json:"content"`
	ToolCallID string          `json:"tool_call_id,omitempty"`
	ToolCalls  []OpenAIToolCall `json:"tool_calls,omitempty"`
}

type OpenAIToolCall struct {
	ID       string             `json:"id"`
	Type     string             `json:"type"`
	Function OpenAIToolCallFunc `json:"function"`
}

type OpenAIToolCallFunc struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type CompletionRequest struct {
	Model           string        `json:"model"`
	Messages        []ChatMessage `json:"messages"`
	Tools           []OpenAITool  `json:"tools,omitempty"`
	Stream          bool          `json:"stream,omitempty"`
	ReasoningEffort string        `json:"reasoning_effort,omitempty"`
	// Provider-specific extras passed via Hermes build_api_kwargs_extras / extra_body:
	SessionID string `json:"_agy_session_id,omitempty"`
	Effort    string `json:"_agy_effort,omitempty"`
}

type TurnUsage struct {
	PromptTokens     int
	CompletionTokens int
	TotalTokens      int
	CachedTokens     int
	ReasoningTokens  int
}

type CompletionResult struct {
	Model        string
	Text         string
	Reasoning    string
	ToolCalls    []OpenAIToolCall
	FinishReason string
	Usage        TurnUsage
}

type DeltaFunc func(kind, text string)

type normEntry struct {
	Role      string
	Text      string
	ImageHash string
	CallIDs   string
}

type rawTurnUsage struct {
	Input      int
	Output     int
	CachedRead int
	Thought    int
}

type Conversation struct {
	Key             string
	Strict          bool
	Chan            *SessionChannel
	Seen            []normEntry
	Held            []*HeldCall
	OfferedSpecs    map[string]MCPToolSpec
	LastUsed        time.Time
	LastPromptAt    time.Time
	LastUsedTokens  int
	TurnBase        rawTurnUsage // cumulative agy turnUsage snapshot from previous Hermes step
	Broken          bool
	SilentCompacted bool
	mu              sync.Mutex
}

type EngineConfig struct {
	StateDir       string
	Auth           string
	AgyPath        string
	MCPURL         string
	MCPToken       string
	ContextClamp   int
	BatchEnable    bool
	IOWarnMBPerMin int64
	DisableAutoUpd bool
	WireLogPath    string
}

type Engine struct {
	cfg            EngineConfig
	bridge         *MCPBridge
	runtimeFactory func(AgyConfig, *MCPBridge) (*AgyRuntime, error)

	mu             sync.Mutex
	rt             *AgyRuntime
	knownTools     map[string]bool
	convs          map[string]*Conversation
	keyLocks       map[string]*sync.Mutex
	starting       int
	dynamicCeiling int
}

func newEngine(cfg EngineConfig, bridge *MCPBridge) *Engine {
	if cfg.ContextClamp <= 0 {
		cfg.ContextClamp = defaultContextClamp
	}
	e := &Engine{
		cfg:            cfg,
		bridge:         bridge,
		runtimeFactory: startAgyRuntime,
		knownTools:     loadKnownTools(cfg.StateDir),
		convs:          map[string]*Conversation{},
		keyLocks:       map[string]*sync.Mutex{},
		dynamicCeiling: cfg.ContextClamp,
	}
	bridge.onCall = e.handleMCPCall
	return e
}

func knownToolsPath(stateDir string) string {
	return filepath.Join(stateDir, "known_tools.json")
}

func loadKnownTools(stateDir string) map[string]bool {
	out := map[string]bool{}
	if stateDir == "" {
		return out
	}
	data, err := os.ReadFile(knownToolsPath(stateDir))
	if err != nil {
		return out
	}
	var names []string
	if json.Unmarshal(data, &names) == nil {
		for _, n := range names {
			if n != "" {
				out[n] = true
			}
		}
	}
	return out
}

func saveKnownTools(stateDir string, tools map[string]bool) {
	if stateDir == "" {
		return
	}
	_ = os.MkdirAll(stateDir, 0o700)
	names := make([]string, 0, len(tools))
	for k := range tools {
		names = append(names, k)
	}
	sort.Strings(names)
	data, err := json.MarshalIndent(names, "", "  ")
	if err != nil {
		return
	}
	tmp := knownToolsPath(stateDir) + ".tmp"
	if os.WriteFile(tmp, data, 0o600) == nil {
		_ = os.Rename(tmp, knownToolsPath(stateDir))
	}
}

func (e *Engine) EffectiveContext() int {
	e.mu.Lock()
	ceil := e.dynamicCeiling
	rt := e.rt
	e.mu.Unlock()
	if rt != nil {
		if obs := rt.ObservedContextSize(); obs > 0 && obs < ceil {
			return obs
		}
	}
	return ceil
}

func (e *Engine) lowerCeiling(newLimit int, reason string) {
	if newLimit < 16000 {
		newLimit = 16000
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if newLimit < e.dynamicCeiling {
		log.Printf("agy-hermes: lowering effective context ceiling %d -> %d (%s)", e.dynamicCeiling, newLimit, reason)
		e.dynamicCeiling = newLimit
	}
}

func (e *Engine) Models() []ModelInfo {
	e.mu.Lock()
	rt := e.rt
	e.mu.Unlock()
	if rt != nil && !rt.closed.Load() {
		if ms := rt.Models(); len(ms) > 0 {
			return ms
		}
	}
	// Fallback: probe `agy models` CLI if runtime hasn't opened a session yet.
	return fetchCLIModels(e.cfg.AgyPath)
}

func (e *Engine) RuntimeStatus() map[string]any {
	e.mu.Lock()
	rt := e.rt
	convCount := len(e.convs)
	ceil := e.dynamicCeiling
	e.mu.Unlock()
	st := map[string]any{
		"version":           appVersion,
		"conversations":     convCount,
		"effective_context": e.EffectiveContext(),
		"context_clamp":     ceil,
		"batch_enabled":     e.cfg.BatchEnable,
		"agy_running":       rt != nil && !rt.closed.Load(),
	}
	if rt != nil && !rt.closed.Load() {
		st["agy_version"] = rt.AgentVersion()
		st["observed_context"] = rt.ObservedContextSize()
	}
	return st
}

func (e *Engine) Close() {
	e.mu.Lock()
	rt := e.rt
	e.rt = nil
	for _, c := range e.convs {
		for _, h := range c.Held {
			h.Answer("agy-hermes: shutting down", true)
		}
	}
	e.convs = map[string]*Conversation{}
	e.mu.Unlock()
	if rt != nil {
		rt.Close()
	}
}

// handleMCPCall is called by MCPBridge when agy invokes an MCP tool.
func (e *Engine) handleMCPCall(sid, mcpName string, args map[string]any) (*HeldCall, error) {
	e.mu.Lock()
	rt := e.rt
	var conv *Conversation
	for _, c := range e.convs {
		if c.Chan != nil && c.Chan.SID == sid {
			conv = c
			break
		}
	}
	e.mu.Unlock()

	if rt == nil || sid == "" {
		return nil, errors.New("agy-hermes: no active session for this MCP call")
	}
	ch := rt.ActiveChannel(sid)
	if ch == nil || conv == nil {
		return nil, errors.New("agy-hermes: no active Hermes turn for this conversation")
	}

	// Snapshot offered specs for this turn.
	offered := conv.OfferedSpecs
	var held *HeldCall
	if mcpName == batchToolName && e.cfg.BatchEnable {
		subs, err := parseBatchSubCalls(args, offered)
		if err != nil {
			return nil, err
		}
		held = newHeldCall(sid, mcpName, true, subs)
	} else {
		spec, ok := offered[mcpName]
		if !ok {
			return nil, fmt.Errorf("agy-hermes: tool %q was not offered in this turn", mcpName)
		}
		if err := validateArgsAgainstSchema(mcpName, args, spec); err != nil {
			return nil, err
		}
		sub := SubCall{
			ID:        "call_" + randHex(8),
			Name:      mcpName,
			Arguments: args,
		}
		held = newHeldCall(sid, mcpName, false, []SubCall{sub})
	}
	ch.Events <- ACPEvent{Kind: "call", Call: held}
	return held, nil
}

func (e *Engine) ensureRuntime(specs map[string]MCPToolSpec) (*AgyRuntime, []string, error) {
	e.mu.Lock()
	defer e.mu.Unlock()

	rt := e.rt
	alive := rt != nil && !rt.closed.Load()
	var missing []string
	for name := range specs {
		if !alive || !rt.HasEager(name) {
			missing = append(missing, name)
		}
	}
	sort.Strings(missing)

	needRestart := !alive
	if alive && (len(missing) > 0 || rt.recycleOnIdle.Load()) {
		busy := e.starting > 0
		if !busy {
			for _, c := range e.convs {
				if len(c.Held) > 0 || (c.Chan != nil && c.Chan.turnActive.Load()) {
					busy = true
					break
				}
			}
		}
		if busy {
			if len(missing) > 0 {
				log.Printf("agy-hermes: new tools %v arrived while busy; usable via %s until idle reload", missing, batchToolName)
			}
		} else {
			needRestart = true
		}
	}

	if needRestart {
		if rt != nil {
			reason := "exited"
			if alive && rt.recycleOnIdle.Load() {
				reason = "SSD I/O watchdog recycle"
			} else if alive && len(missing) > 0 {
				reason = "new tools: " + strings.Join(missing, ", ")
			}
			log.Printf("agy-hermes: restarting agy (%s)", reason)
			for _, c := range e.convs {
				for _, h := range c.Held {
					h.Answer("agy-hermes: runtime restarted", true)
				}
			}
			e.convs = map[string]*Conversation{}
			rt.Close()
			e.rt = nil
		}
		changed := false
		for name := range specs {
			if !e.knownTools[name] {
				e.knownTools[name] = true
				changed = true
			}
		}
		if changed {
			saveKnownTools(e.cfg.StateDir, e.knownTools)
		}
		eager := make([]string, 0, len(e.knownTools))
		for k := range e.knownTools {
			eager = append(eager, k)
		}
		sort.Strings(eager)

		e.bridge.Offer(specs)
		newRT, err := e.runtimeFactory(AgyConfig{
			Auth:           e.cfg.Auth,
			AgyPath:        e.cfg.AgyPath,
			MCPURL:         e.cfg.MCPURL,
			MCPToken:       e.cfg.MCPToken,
			EagerTools:     eager,
			IOWarnMBPerMin: e.cfg.IOWarnMBPerMin,
			DisableAutoUpd: e.cfg.DisableAutoUpd,
			WireLogPath:    e.cfg.WireLogPath,
		}, e.bridge)
		if err != nil {
			return nil, nil, err
		}
		e.rt = newRT
		rt = newRT
		missing = nil
	} else {
		e.bridge.Offer(specs)
	}
	e.starting++
	return rt, missing, nil
}

func (e *Engine) keyLock(key string) *sync.Mutex {
	e.mu.Lock()
	defer e.mu.Unlock()
	lk, ok := e.keyLocks[key]
	if !ok {
		lk = &sync.Mutex{}
		e.keyLocks[key] = lk
	}
	return lk
}

func (e *Engine) expireIdleHeld(rt *AgyRuntime) {
	now := time.Now()
	e.mu.Lock()
	var stale []*Conversation
	for _, c := range e.convs {
		if len(c.Held) > 0 && now.Sub(c.LastUsed) > heldIdleTimeout {
			stale = append(stale, c)
		}
	}
	e.mu.Unlock()
	for _, c := range stale {
		if !c.mu.TryLock() {
			continue
		}
		if len(c.Held) > 0 && time.Since(c.LastUsed) > heldIdleTimeout {
			log.Printf("agy-hermes: dropping idle held conversation %s", c.Key)
			e.abandonLocked(rt, c)
			c.mu.Unlock()
			e.dropConv(rt, c)
		} else {
			c.mu.Unlock()
		}
	}
}

func (e *Engine) abandonLocked(rt *AgyRuntime, c *Conversation) {
	c.Broken = true
	if rt != nil && c.Chan != nil {
		rt.Cancel(c.Chan)
	}
	for _, h := range c.Held {
		h.Answer(abandonedCallText, true)
	}
	c.Held = nil
	flushEvents(c.Chan)
}

func (e *Engine) dropConv(rt *AgyRuntime, c *Conversation) {
	if rt != nil && c.Chan != nil {
		rt.CloseSession(c.Chan.SID)
	}
	flushEvents(c.Chan)
	e.mu.Lock()
	if e.convs[c.Key] == c {
		delete(e.convs, c.Key)
	}
	e.mu.Unlock()
}

func flushEvents(ch *SessionChannel) {
	if ch == nil {
		return
	}
	for {
		select {
		case ev := <-ch.Events:
			if ev.Kind == "call" && ev.Call != nil {
				ev.Call.Answer(abandonedCallText, true)
			}
		default:
			return
		}
	}
}

func (e *Engine) newConv(ctx context.Context, rt *AgyRuntime, key string, strict bool) (*Conversation, error) {
	ch, err := rt.OpenSession(ctx)
	if err != nil {
		return nil, err
	}
	conv := &Conversation{
		Key:      key,
		Strict:   strict,
		Chan:     ch,
		LastUsed: time.Now(),
	}
	var evicted []*Conversation
	e.mu.Lock()
	e.convs[key] = conv
	if len(e.convs) > maxConversations {
		// Evict oldest idle conversation(s).
		all := make([]*Conversation, 0, len(e.convs))
		for _, c := range e.convs {
			if c != conv && len(c.Held) == 0 && (c.Chan == nil || !c.Chan.turnActive.Load()) {
				all = append(all, c)
			}
		}
		sort.Slice(all, func(i, j int) bool { return all[i].LastUsed.Before(all[j].LastUsed) })
		for len(e.convs) > maxConversations && len(all) > 0 {
			old := all[0]
			all = all[1:]
			delete(e.convs, old.Key)
			evicted = append(evicted, old)
		}
	}
	e.mu.Unlock()
	for _, old := range evicted {
		rt.CloseSession(old.Chan.SID)
	}
	return conv, nil
}

// Complete runs one OpenAI chat completion step against the persistent agy runtime.
func (e *Engine) Complete(ctx context.Context, req CompletionRequest, onDelta DeltaFunc) (*CompletionResult, error) {
	specs := openAIToolsToMCP(req.Tools)
	key, strict := conversationKey(req)
	norm := normalizeMessages(req.Messages, strict)

	wantModel := req.Model
	if wantModel == "default" || wantModel == "agy" || wantModel == "agy-hermes" || wantModel == "agy-acp" {
		wantModel = ""
	}
	wantEffort := req.Effort
	if wantEffort == "" {
		wantEffort = req.ReasoningEffort
	}

	rt, missingTools, err := e.ensureRuntime(specs)
	if err != nil {
		return nil, err
	}
	defer func() {
		e.mu.Lock()
		e.starting--
		e.mu.Unlock()
	}()
	e.expireIdleHeld(rt)

	// Serialize per-key session lookup/creation.
	kLock := e.keyLock(key)
	kLock.Lock()
	conv, err := e.startTurn(ctx, rt, key, strict, req.Messages, norm, specs, missingTools, wantModel, wantEffort)
	kLock.Unlock()
	if err != nil {
		return nil, err
	}
	defer conv.mu.Unlock()

	res, err := e.collectTurn(ctx, rt, conv, norm, req.Model, onDelta)
	if err != nil {
		e.abandonLocked(rt, conv)
		return nil, err
	}
	return res, nil
}

func (e *Engine) startTurn(
	ctx context.Context,
	rt *AgyRuntime,
	key string,
	strict bool,
	messages []ChatMessage,
	norm []normEntry,
	specs map[string]MCPToolSpec,
	missingTools []string,
	wantModel, wantEffort string,
) (*Conversation, error) {
	e.mu.Lock()
	conv := e.convs[key]
	e.mu.Unlock()

	if conv != nil {
		conv.mu.Lock()
		e.mu.Lock()
		stillValid := e.convs[key] == conv && e.rt == rt && !rt.closed.Load()
		e.mu.Unlock()
		if !stillValid {
			conv.mu.Unlock()
			conv = nil
		}
	}

	if conv != nil {
		conv.OfferedSpecs = specs
		conv.LastUsed = time.Now()
		var rest []ChatMessage
		if !conv.Broken && isPrefix(conv.Seen, norm) && len(messages) >= len(conv.Seen) {
			rest = messages[len(conv.Seen):]
		}

		// Case 1: Resume held tool call(s) inside the same agy turn.
		if len(conv.Held) > 0 && len(rest) > 0 && allToolOrUser(rest) && hasRole(rest, "tool") {
			e.resolveHeld(conv, rest)
			conv.Seen = norm
			return conv, nil
		}

		// Case 2: Follow-up user message in the same ACP session (prompt cache hit!).
		if len(conv.Held) == 0 && !conv.Chan.turnActive.Load() && len(rest) > 0 && allRole(rest, "user") {
			if err := rt.SelectModel(ctx, conv.Chan, wantModel, wantEffort); err != nil {
				conv.mu.Unlock()
				return nil, err
			}
			flushEvents(conv.Chan)
			if !conv.LastPromptAt.IsZero() && time.Since(conv.LastPromptAt) > 60*time.Second {
				log.Printf("agy-hermes: inter-turn gap %.0fs (>60s prompt cache TTL) on %s", time.Since(conv.LastPromptAt).Seconds(), key)
			}
			conv.LastPromptAt = time.Now()
			conv.TurnBase = rawTurnUsage{}
			blocks := userBlocks(rest, rt.SupportsImageInput(), e.extraBatchHint(missingTools))
			if err := rt.Prompt(conv.Chan, blocks); err != nil {
				conv.mu.Unlock()
				return nil, err
			}
			return conv, nil
		}

		// History diverged (compression, edit, retry, broken): drop and recreate cleanly.
		log.Printf("agy-hermes: history diverged for %s; opening fresh ACP session", key)
		e.abandonLocked(rt, conv)
		conv.mu.Unlock()
		e.dropConv(rt, conv)
	}

	conv, err := e.newConv(ctx, rt, key, strict)
	if err != nil {
		return nil, err
	}
	conv.mu.Lock()
	conv.OfferedSpecs = specs
	conv.LastPromptAt = time.Now()
	if err := rt.SelectModel(ctx, conv.Chan, wantModel, wantEffort); err != nil {
		conv.mu.Unlock()
		e.dropConv(rt, conv)
		return nil, err
	}
	blocks := flattenMessages(messages, rt.SupportsImageInput(), e.initialBatchHint(specs, missingTools))
	if err := rt.Prompt(conv.Chan, blocks); err != nil {
		conv.mu.Unlock()
		e.dropConv(rt, conv)
		return nil, err
	}
	return conv, nil
}

func (e *Engine) initialBatchHint(specs map[string]MCPToolSpec, missingTools []string) string {
	if !e.cfg.BatchEnable || len(specs) < 2 {
		return ""
	}
	hint := fmt.Sprintf("[Tool batching] When you need 2 or more independent tool calls in one step, prefer calling %s with a calls array [{tool, arguments}, ...] so they run in a single batched round-trip.", batchToolName)
	if len(missingTools) > 0 {
		hint += fmt.Sprintf(" Newly added tools (%s) are callable immediately via %s.", strings.Join(missingTools, ", "), batchToolName)
	}
	return hint
}

func (e *Engine) extraBatchHint(missingTools []string) string {
	if !e.cfg.BatchEnable || len(missingTools) == 0 {
		return ""
	}
	return fmt.Sprintf("[Note: newly added tools (%s) are callable immediately via %s.]", strings.Join(missingTools, ", "), batchToolName)
}

func (e *Engine) resolveHeld(conv *Conversation, rest []ChatMessage) {
	results := map[string]string{}
	var steer []string
	for _, m := range rest {
		switch m.Role {
		case "tool":
			results[m.ToolCallID] = textOf(m.Content)
		case "user":
			if t := strings.TrimSpace(textOf(m.Content)); t != "" {
				steer = append(steer, t)
			}
		}
	}
	steerSuffix := ""
	if len(steer) > 0 {
		steerSuffix = "\n\n[The user added while the tool ran:]\n" + strings.Join(steer, "\n\n")
	}

	for i, h := range conv.Held {
		isLast := i == len(conv.Held)-1
		if !h.IsBatch && len(h.SubCalls) == 1 {
			sub := h.SubCalls[0]
			out, ok := results[sub.ID]
			isErr := !ok
			if !ok {
				out = droppedCallText
			}
			if isLast && steerSuffix != "" {
				out += steerSuffix
			}
			h.Answer(out, isErr)
			continue
		}
		// Pack all sub-call results into one JSON response for hermes_batch.
		type batchResItem struct {
			Tool   string `json:"tool"`
			OK     bool   `json:"ok"`
			Output string `json:"output"`
		}
		items := make([]batchResItem, 0, len(h.SubCalls))
		allDropped := true
		for _, sub := range h.SubCalls {
			out, ok := results[sub.ID]
			if ok {
				allDropped = false
			} else {
				out = droppedCallText
			}
			items = append(items, batchResItem{Tool: sub.Name, OK: ok, Output: out})
		}
		b, _ := json.Marshal(map[string]any{"results": items})
		text := string(b)
		if isLast && steerSuffix != "" {
			text += steerSuffix
		}
		h.Answer(text, allDropped)
	}
	conv.Held = nil
}

func (e *Engine) collectTurn(
	ctx context.Context,
	rt *AgyRuntime,
	conv *Conversation,
	norm []normEntry,
	reqModel string,
	onDelta DeltaFunc,
) (*CompletionResult, error) {
	var textBuf, reasonBuf strings.Builder
	var heldCalls []*HeldCall
	var usage TurnUsage
	var latestRaw rawTurnUsage
	sawRaw := false
	latestUsed := 0
	stopReason := "end_turn"
	prevUsed := conv.LastUsedTokens

	coalesceTimer := time.NewTimer(time.Hour)
	coalesceTimer.Stop()
	defer coalesceTimer.Stop()

loop:
	for {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()

		case <-coalesceTimer.C:
			// We received one or more parked MCP calls and quiet window elapsed; hand back to Hermes.
			break loop

		case ev := <-conv.Chan.Events:
			switch ev.Kind {
			case "update":
				upd, _ := ev.Update["update"].(map[string]any)
				if upd == nil {
					continue
				}
				switch upd["sessionUpdate"] {
				case "agent_message_chunk":
					if c, ok := upd["content"].(map[string]any); ok {
						if txt, _ := c["text"].(string); txt != "" {
							textBuf.WriteString(txt)
							if onDelta != nil {
								onDelta("text", txt)
							}
						}
					}
				case "agent_thought_chunk":
					if c, ok := upd["content"].(map[string]any); ok {
						if txt, _ := c["text"].(string); txt != "" {
							reasonBuf.WriteString(txt)
							if onDelta != nil {
								onDelta("reasoning", txt)
							}
						}
					}
				case "usage_update":
					used := int(asFloat(upd["used"]))
					if used > 0 {
						// Silent compaction detector (#1432): if used dropped >40% mid-session without Hermes compressing.
						if prevUsed > 50000 && used < (prevUsed*60)/100 {
							conv.SilentCompacted = true
							e.lowerCeiling((prevUsed*90)/100, fmt.Sprintf("detected silent agy compaction (%d -> %d)", prevUsed, used))
						}
						prevUsed = used
						latestUsed = used
						conv.LastUsedTokens = used
					}
					if meta, ok := upd["_meta"].(map[string]any); ok {
						if ag, ok := meta["antigravity"].(map[string]any); ok {
							if tu, ok := ag["turnUsage"].(map[string]any); ok {
								// agy's turnUsage is CUMULATIVE across all steps in one session/prompt turn.
								// Record latest cumulative values here; compute per-step delta once turn settles.
								latestRaw = rawTurnUsage{
									Input:      int(asFloat(tu["inputTokens"])),
									Output:     int(asFloat(tu["outputTokens"])),
									CachedRead: int(asFloat(tu["cachedReadTokens"])),
									Thought:    int(asFloat(tu["thoughtTokens"])),
								}
								sawRaw = true
							}
						}
					}
				}

			case "call":
				if ev.Call != nil && !ev.Call.IsCancelled() {
					heldCalls = append(heldCalls, ev.Call)
					// Tiny 50ms window to collect any already-dispatched sibling call without hurting latency.
					coalesceTimer.Reset(50 * time.Millisecond)
				}

			case "end":
				if errObj, ok := ev.EndMsg["error"]; ok && errObj != nil {
					msg := formatRPCError(errObj)
					if looksLikeContextOverflow(msg) {
						if conv.LastUsedTokens > 16000 {
							e.lowerCeiling((conv.LastUsedTokens*90)/100, "context overflow error from agy")
						}
						return nil, &ContextOverflowError{Limit: e.EffectiveContext(), Message: msg}
					}
					return nil, fmt.Errorf("agy turn error: %s", msg)
				}
				if res, ok := ev.EndMsg["result"].(map[string]any); ok {
					if sr, _ := res["stopReason"].(string); sr != "" {
						stopReason = sr
					}
				}
				break loop
			}
		}
	}

	// Filter out calls cancelled while waiting.
	activeCalls := heldCalls[:0]
	for _, h := range heldCalls {
		if !h.IsCancelled() {
			activeCalls = append(activeCalls, h)
		}
	}

	var toolCalls []OpenAIToolCall
	var callIDs []string
	for _, h := range activeCalls {
		for _, sub := range h.SubCalls {
			argJSON, _ := json.Marshal(sub.Arguments)
			toolCalls = append(toolCalls, OpenAIToolCall{
				ID:   sub.ID,
				Type: "function",
				Function: OpenAIToolCallFunc{
					Name:      sub.Name,
					Arguments: string(argJSON),
				},
			})
			callIDs = append(callIDs, sub.ID)
		}
	}

	conv.Held = activeCalls
	assistantEntry := normEntry{
		Role:    "assistant",
		CallIDs: strings.Join(callIDs, ","),
	}
	if conv.Strict {
		assistantEntry.Text = strings.TrimSpace(textBuf.String())
	}
	conv.Seen = append(append([]normEntry(nil), norm...), assistantEntry)
	if conv.SilentCompacted && len(activeCalls) == 0 {
		// Force clean resync on the next turn after silent agy compaction.
		conv.Broken = true
	}

	finishReason := "stop"
	if len(toolCalls) > 0 {
		finishReason = "tool_calls"
	} else {
		switch stopReason {
		case "max_tokens", "max_turn_requests":
			finishReason = "length"
		case "refusal":
			finishReason = "content_filter"
		}
	}
	// Convert agy's cumulative turnUsage into exact per-step OpenAI usage so Hermes
	// neither double-counts tokens across tool steps nor inflates its compaction anchor.
	if sawRaw {
		base := conv.TurnBase
		if latestRaw.Input < base.Input || latestRaw.Output < base.Output {
			base = rawTurnUsage{}
		}
		usage.PromptTokens = max(0, latestRaw.Input-base.Input)
		usage.CompletionTokens = max(0, latestRaw.Output-base.Output)
		usage.CachedTokens = max(0, latestRaw.CachedRead-base.CachedRead)
		usage.ReasoningTokens = max(0, latestRaw.Thought-base.Thought)
		conv.TurnBase = latestRaw
		// If agy executed >1 internal step (e.g. denied tool retry) before yielding,
		// clamp prompt_tokens to actual single-step context occupancy (`used`) so
		// Hermes's ContextCompressor anchor never overshoots reality.
		if latestUsed > 0 && usage.PromptTokens > latestUsed {
			capped := latestUsed - usage.CompletionTokens
			if capped <= 0 {
				capped = latestUsed
			}
			usage.PromptTokens = capped
		}
		if usage.PromptTokens == 0 && latestUsed > 0 {
			usage.PromptTokens = latestUsed
		}
		if usage.CachedTokens > usage.PromptTokens {
			usage.CachedTokens = usage.PromptTokens
		}
		usage.TotalTokens = usage.PromptTokens + usage.CompletionTokens
	} else if latestUsed > 0 {
		usage.PromptTokens = latestUsed
		usage.TotalTokens = latestUsed
	}

	modelOut := reqModel
	if modelOut == "" {
		modelOut = conv.Chan.ModelID
	}
	return &CompletionResult{
		Model:        modelOut,
		Text:         textBuf.String(),
		Reasoning:    reasonBuf.String(),
		ToolCalls:    toolCalls,
		FinishReason: finishReason,
		Usage:        usage,
	}, nil
}

func looksLikeContextOverflow(msg string) bool {
	low := strings.ToLower(msg)
	for _, kw := range []string{
		"context length", "context_length", "maximum context",
		"token limit", "too many tokens", "exceeds the maximum number of tokens",
		"input token count", "prompt is too long",
	} {
		if strings.Contains(low, kw) {
			return true
		}
	}
	return false
}

// -- message helpers --

func conversationKey(req CompletionRequest) (string, bool) {
	if s := strings.TrimSpace(req.SessionID); s != "" {
		return "sid:" + s, false
	}
	norm := normalizeMessages(req.Messages, true)
	h := sha1.New()
	limit := len(norm)
	if limit > 2 {
		limit = 2
	}
	for i := 0; i < limit; i++ {
		fmt.Fprintf(h, "%s|%s|%s\n", norm[i].Role, norm[i].Text, norm[i].ImageHash)
	}
	return "anon:" + hex.EncodeToString(h.Sum(nil))[:16], true
}

func normalizeMessages(msgs []ChatMessage, strict bool) []normEntry {
	out := make([]normEntry, 0, len(msgs))
	for _, m := range msgs {
		switch m.Role {
		case "system", "developer":
			out = append(out, normEntry{Role: "system", Text: strings.TrimSpace(textOf(m.Content))})
		case "user":
			imgs := imagesOf(m.Content)
			ih := ""
			if len(imgs) > 0 {
				h := sha1.New()
				for _, im := range imgs {
					h.Write([]byte(im.Data))
				}
				ih = hex.EncodeToString(h.Sum(nil))[:12]
			}
			out = append(out, normEntry{Role: "user", Text: strings.TrimSpace(textOf(m.Content)), ImageHash: ih})
		case "assistant":
			ids := make([]string, 0, len(m.ToolCalls))
			for _, tc := range m.ToolCalls {
				ids = append(ids, tc.ID)
			}
			e := normEntry{Role: "assistant", CallIDs: strings.Join(ids, ",")}
			if strict {
				e.Text = strings.TrimSpace(textOf(m.Content))
			}
			out = append(out, e)
		case "tool":
			out = append(out, normEntry{Role: "tool", CallIDs: m.ToolCallID, Text: strings.TrimSpace(textOf(m.Content))})
		}
	}
	return out
}

func isPrefix(prefix, full []normEntry) bool {
	if len(prefix) > len(full) {
		return false
	}
	for i := range prefix {
		if prefix[i] != full[i] {
			return false
		}
	}
	return true
}

func allRole(msgs []ChatMessage, role string) bool {
	for _, m := range msgs {
		if m.Role != role {
			return false
		}
	}
	return true
}

func allToolOrUser(msgs []ChatMessage) bool {
	for _, m := range msgs {
		if m.Role != "tool" && m.Role != "user" {
			return false
		}
	}
	return true
}

func hasRole(msgs []ChatMessage, role string) bool {
	for _, m := range msgs {
		if m.Role == role {
			return true
		}
	}
	return false
}

func textOf(content any) string {
	if content == nil {
		return ""
	}
	if s, ok := content.(string); ok {
		return s
	}
	arr, ok := content.([]any)
	if !ok {
		return fmt.Sprintf("%v", content)
	}
	var parts []string
	for _, item := range arr {
		switch p := item.(type) {
		case string:
			parts = append(parts, p)
		case map[string]any:
			switch p["type"] {
			case "text", "input_text", "output_text":
				if t, _ := p["text"].(string); t != "" {
					parts = append(parts, t)
				}
			case "image_url", "input_image", "image":
				parts = append(parts, "[image]")
			}
		}
	}
	return strings.Join(parts, "\n")
}

type imgBlob struct {
	Mime string
	Data string
}

func imagesOf(content any) []imgBlob {
	arr, ok := content.([]any)
	if !ok {
		return nil
	}
	var out []imgBlob
	for _, item := range arr {
		p, ok := item.(map[string]any)
		if !ok {
			continue
		}
		if p["type"] != "image_url" && p["type"] != "input_image" {
			continue
		}
		var urlStr string
		switch u := p["image_url"].(type) {
		case string:
			urlStr = u
		case map[string]any:
			urlStr, _ = u["url"].(string)
		}
		if strings.HasPrefix(urlStr, "data:") {
			if head, data, found := strings.Cut(urlStr[5:], ";base64,"); found && data != "" {
				if head == "" {
					head = "image/png"
				}
				out = append(out, imgBlob{Mime: head, Data: data})
			}
		}
	}
	return out
}

func userBlocks(msgs []ChatMessage, allowImg bool, extraHint string) []map[string]any {
	var blocks []map[string]any
	if extraHint != "" {
		blocks = append(blocks, map[string]any{"type": "text", "text": extraHint})
	}
	for _, m := range msgs {
		if t := textOf(m.Content); t != "" {
			blocks = append(blocks, map[string]any{"type": "text", "text": t})
		}
		if allowImg {
			for _, im := range imagesOf(m.Content) {
				blocks = append(blocks, map[string]any{"type": "image", "mimeType": im.Mime, "data": im.Data})
			}
		}
	}
	if len(blocks) == 0 {
		blocks = append(blocks, map[string]any{"type": "text", "text": ""})
	}
	return blocks
}

func flattenMessages(msgs []ChatMessage, allowImg bool, batchHint string) []map[string]any {
	var sb strings.Builder
	var imgs []imgBlob
	var sysParts []string
	var rest []ChatMessage
	for _, m := range msgs {
		if m.Role == "system" || m.Role == "developer" {
			if t := strings.TrimSpace(textOf(m.Content)); t != "" {
				sysParts = append(sysParts, t)
			}
		} else {
			rest = append(rest, m)
		}
	}
	if batchHint != "" {
		sysParts = append(sysParts, batchHint)
	}
	if len(sysParts) > 0 {
		sb.WriteString("<system_instructions>\n")
		sb.WriteString(strings.Join(sysParts, "\n\n"))
		sb.WriteString("\n</system_instructions>\n\n")
	}
	if len(rest) == 1 && rest[0].Role == "user" {
		sb.WriteString(textOf(rest[0].Content))
		if allowImg {
			imgs = append(imgs, imagesOf(rest[0].Content)...)
		}
	} else {
		for _, m := range rest {
			switch m.Role {
			case "user":
				sb.WriteString("[User]\n")
				sb.WriteString(textOf(m.Content))
				sb.WriteString("\n\n")
				if allowImg {
					imgs = append(imgs, imagesOf(m.Content)...)
				}
			case "assistant":
				sb.WriteString("[Assistant]\n")
				if t := textOf(m.Content); t != "" {
					sb.WriteString(t)
					sb.WriteString("\n")
				}
				for _, tc := range m.ToolCalls {
					fmt.Fprintf(&sb, "[Called tool %s(%s)]\n", tc.Function.Name, tc.Function.Arguments)
				}
				sb.WriteString("\n")
			case "tool":
				fmt.Fprintf(&sb, "[Tool result %s]\n%s\n\n", m.ToolCallID, textOf(m.Content))
			}
		}
	}
	blocks := []map[string]any{{"type": "text", "text": strings.TrimSpace(sb.String())}}
	for _, im := range imgs {
		blocks = append(blocks, map[string]any{"type": "image", "mimeType": im.Mime, "data": im.Data})
	}
	return blocks
}

func envInt(name string, def int) int {
	if s := strings.TrimSpace(os.Getenv(name)); s != "" {
		if n, err := strconv.Atoi(s); err == nil && n > 0 {
			return n
		}
	}
	return def
}
