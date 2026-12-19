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
	// Native compaction must not lower the ceiling for other sessions.
	if got := eng.EffectiveContext(); got != 240000 {
		t.Fatalf("context ceiling changed after agy compaction: %d", got)
	}

	// Now simulate Hermes returning both tool results -> resolves the single held batch HTTP request!
	eng.resolveHeld(conv, []ChatMessage{
		{Role: "tool", ToolCallID: res.ToolCalls[0].ID, Content: "CONTENT_A"},
		{Role: "tool", ToolCallID: res.ToolCalls[1].ID, Content: "CONTENT_B"},
	}, "")
	select {
	case mcpResp := <-mcpDone:
		if !strings.Contains(mcpResp, "CONTENT_A") || !strings.Contains(mcpResp, "CONTENT_B") {
			t.Fatalf("expected packed batch results in MCP response, got: %s", mcpResp)
		}
	case <-time.After(3 * time.Second):
		t.Fatalf("timed out waiting for held MCP batch HTTP response")
	}
}

func TestPerStepUsageDeltaNoDoubleCount(t *testing.T) {
	bridge := newMCPBridge("tok", true)
	eng := newEngine(EngineConfig{ContextClamp: 240000, BatchEnable: true}, bridge)
	rt := &AgyRuntime{
		bridge:          bridge,
		channels:        map[string]*SessionChannel{},
		observedCtxSize: 1048576,
	}
	ch := &SessionChannel{SID: "s-usage", Events: make(chan ACPEvent, 32), ModelID: "gemini-4-neon-low"}
	ch.turnActive.Store(true)
	rt.channels["s-usage"] = ch
	conv := &Conversation{Key: "sid:u", Chan: ch, LastUsed: time.Now()}

	sendUsage := func(used, in, out, cache, thought int) {
		ch.Events <- ACPEvent{Kind: "update", Update: map[string]any{
			"sessionId": "s-usage",
			"update": map[string]any{
				"sessionUpdate": "usage_update",
				"used":          float64(used),
				"size":          1048576.0,
				"_meta": map[string]any{
					"antigravity": map[string]any{
						"turnUsage": map[string]any{
							"inputTokens":      float64(in),
							"outputTokens":     float64(out),
							"cachedReadTokens": float64(cache),
							"thoughtTokens":    float64(thought),
						},
					},
				},
			},
		}}
	}

	// Step 1: 48,000 input (40,000 cached), 500 output -> used = 48,500
	sendUsage(48500, 48000, 500, 40000, 200)
	ch.Events <- ACPEvent{Kind: "end", EndMsg: map[string]any{"result": map[string]any{"stopReason": "end_turn"}}}
	r1, err := eng.collectTurn(context.Background(), rt, conv, nil, "gemini-4-neon", nil)
	if err != nil {
		t.Fatalf("step 1: %v", err)
	}
	if r1.Usage.PromptTokens != 48000 || r1.Usage.CompletionTokens != 500 || r1.Usage.CachedTokens != 40000 || r1.Usage.ReasoningTokens != 200 {
		t.Fatalf("step 1 usage mismatch: %+v", r1.Usage)
	}

	// Step 2 inside the SAME agy turn: agy reports CUMULATIVE turnUsage (98,000 in, 900 out, 85,000 cached, 350 thought),
	// while current context occupancy `used` is 50,400. Delta must be 50,000 in / 400 out / 45,000 cached / 150 thought!
	sendUsage(50400, 98000, 900, 85000, 350)
	ch.Events <- ACPEvent{Kind: "end", EndMsg: map[string]any{"result": map[string]any{"stopReason": "end_turn"}}}
	r2, err := eng.collectTurn(context.Background(), rt, conv, nil, "gemini-4-neon", nil)
	if err != nil {
		t.Fatalf("step 2: %v", err)
	}
	if r2.Usage.PromptTokens != 50000 || r2.Usage.CompletionTokens != 400 || r2.Usage.CachedTokens != 45000 || r2.Usage.ReasoningTokens != 150 {
		t.Fatalf("step 2 delta mismatch (must NOT report cumulative 98k): %+v", r2.Usage)
	}

	// Step 3: simulate agy running 2 internal steps (e.g. denied tool retry) so delta input (104k) > used (52k).
	// PromptTokens must be clamped to <= used so Hermes never triggers false compaction!
	sendUsage(52500, 202000, 1400, 175000, 500)
	ch.Events <- ACPEvent{Kind: "end", EndMsg: map[string]any{"result": map[string]any{"stopReason": "end_turn"}}}
	r3, err := eng.collectTurn(context.Background(), rt, conv, nil, "gemini-4-neon", nil)
	if err != nil {
		t.Fatalf("step 3: %v", err)
	}
	if r3.Usage.PromptTokens > 52500 || r3.Usage.CachedTokens > r3.Usage.PromptTokens {
		t.Fatalf("step 3 retry clamp failed: %+v", r3.Usage)
	}

	// agy 1.6.0 wire capture: inputTokens excludes cache reads.
	conv.TurnBase = rawTurnUsage{}
	sendUsage(13710, 2512, 198, 11000, 178)
	ch.Events <- ACPEvent{Kind: "end"}
	r4, err := eng.collectTurn(context.Background(), rt, conv, nil, "", nil)
	if err != nil || r4.Usage.PromptTokens != 13512 || r4.Usage.CachedTokens != 11000 || r4.Usage.TotalTokens != 13710 {
		t.Fatalf("cache reads missing: %+v %v", r4, err)
	}
}

type promptWriter func([]byte) (int, error)

func (w promptWriter) Write(b []byte) (int, error) { return w(b) }
func (w promptWriter) Close() error                { return nil }

func TestLongReplayAndCachedFollowup(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	e := newEngine(EngineConfig{}, newMCPBridge("test", false))
	ch := &SessionChannel{SID: "acp", Events: make(chan ACPEvent, 8)}
	conv := &Conversation{Key: "sid:s", Chan: ch, LastUsedTokens: 180000}
	rt := &AgyRuntime{prompts: map[int64]*SessionChannel{}}
	e.rt = rt
	e.convs[conv.Key] = conv
	var sent strings.Builder
	var parts []string
	badReceipt := false
	rt.stdin = promptWriter(func(b []byte) (int, error) {
		var req struct {
			Params struct {
				SessionID string
				Prompt    []struct{ Text string }
			}
		}
		if err := json.Unmarshal(b, &req); err != nil {
			t.Fatal(err)
		}
		if req.Params.SessionID != "acp" || len(req.Params.Prompt) != 1 {
			t.Fatal("wrong session or envelope")
		}
		s := req.Params.Prompt[0].Text
		if len(s) > maxPromptBytes {
			t.Fatal("oversize part")
		}
		parts = append(parts, s)
		reply := "answer"
		if strings.HasPrefix(s, "[Hermes transcript fragment.") {
			_, part, _ := strings.Cut(s, "\n")
			payload, receipt, ok := strings.Cut(part, "\n[Receipt: ")
			if !ok {
				t.Fatal("missing receipt")
			}
			sent.WriteString(payload)
			reply = strings.TrimSuffix(receipt, "]")
			if badReceipt {
				reply = "incorrect"
			}
		} else if strings.HasPrefix(s, "[Final Hermes fragment.") {
			_, payload, _ := strings.Cut(s, "\n")
			sent.WriteString(payload)
		}
		ch.Events <- ACPEvent{Kind: "update", Update: map[string]any{"update": map[string]any{"sessionUpdate": "usage_update", "used": 40000.0}}}
		ch.Events <- ACPEvent{Kind: "update", Update: map[string]any{"update": map[string]any{"sessionUpdate": "agent_message_chunk", "content": map[string]any{"text": reply}}}}
		ch.turnActive.Store(false)
		ch.Events <- ACPEvent{Kind: "end"}
		return len(b), nil
	})
	msgs := []ChatMessage{{Role: "system", Content: "system"}, {Role: "user", Content: "Cua driver?"}, {Role: "tool", ToolCallID: "x", Content: strings.Repeat("確認📁", 50000)}, {Role: "user", Content: "549: compaction"}, {Role: "assistant", Content: "578"}, {Role: "user", Content: "590: 最新の依頼"}}
	blocks := flattenMessages(msgs, false, "")
	if err := e.prompt(ctx, rt, conv, blocks); err != nil {
		t.Fatal(err)
	}
	if len(parts) != 4 || sent.String() != blocks[0]["text"] || !strings.HasSuffix(parts[len(parts)-1], "590: 最新の依頼") {
		t.Fatal("lost or changed history")
	}
	r, err := e.collectTurn(ctx, rt, conv, normalizeMessages(msgs), "", nil)
	if err != nil || r.Text != "answer" || conv.Broken {
		t.Fatalf("bad final reply: %+v %v", r, err)
	}
	msgs = append(msgs, ChatMessage{Role: "assistant", Content: r.Text}, ChatMessage{Role: "user", Content: "596"})
	count := len(parts)
	if _, err = e.Complete(ctx, CompletionRequest{SessionID: "s", Messages: msgs}, nil); err != nil || len(parts) != count+1 || parts[count] != "596" {
		t.Fatalf("compacted session not reused: %v", err)
	}
	badReceipt = true
	if err = e.prompt(ctx, rt, conv, blocks); err == nil || len(parts) != count+2 {
		t.Fatal("continued after invalid receipt")
	}
	if parts[0] != parts[count+1] {
		t.Fatal("repeated replay changed cached prefix")
	}
	if e.RuntimeStatus()["replay_parts"] != int64(4) {
		t.Fatal("missing replay usage")
	}
	// A convenient newline must not turn a two-prompt replay into three.
	badReceipt = false
	before := len(parts)
	if err := e.prompt(ctx, rt, conv, userBlocks([]ChatMessage{{Role: "user", Content: strings.Repeat("a", 100000) + "\n" + strings.Repeat("b", 220000)}}, false, "")); err != nil || len(parts) != before+2 {
		t.Fatalf("extra model request: %d, %v", len(parts)-before, err)
	}
	checkReplay := func(input string, want int) string {
		t.Helper()
		flushEvents(ch)
		sent.Reset()
		start := len(parts)
		if err := e.prompt(ctx, rt, conv, userBlocks([]ChatMessage{{Role: "user", Content: input}}, false, "")); err != nil {
			t.Fatal(err)
		}
		if sent.String() != input || len(parts)-start != want {
			t.Fatalf("replayed %d/%d bytes in %d prompts, want %d", sent.Len(), len(input), len(parts)-start, want)
		}
		return parts[start]
	}
	prefix := strings.Repeat("a", 81850) + "\n" + strings.Repeat("b", 168149)
	if checkReplay(prefix, 2) != checkReplay(prefix+strings.Repeat("c", 250000), 4) {
		t.Error("appending text changed the first replay fragment")
	}
	checkReplay(strings.Repeat("あ", 163699), 3)
}

func TestToolChangesKeepWarmSession(t *testing.T) {
	bridge := newMCPBridge("test", true)
	e := newEngine(EngineConfig{BatchEnable: true}, bridge)
	base := []OpenAITool{{Function: OpenAIFunction{Name: "z"}}, {Function: OpenAIFunction{Name: "a"}}}
	eager := openAIToolsToMCP(base)
	bridge.Offer(eager)
	ch := &SessionChannel{SID: "warm", Events: make(chan ACPEvent, 4)}
	rt := &AgyRuntime{cfg: AgyConfig{EagerTools: eager}, bridge: bridge, channels: map[string]*SessionChannel{"warm": ch}, prompts: map[int64]*SessionChannel{}, ioStopCh: make(chan struct{})}
	e.rt = rt
	e.runtimeFactory = func(AgyConfig, *MCPBridge) (*AgyRuntime, error) {
		t.Fatal("tool change restarted agy")
		return nil, nil
	}
	msgs := []ChatMessage{{Role: "user", Content: strings.Repeat("old", 100000)}, {Role: "assistant", Content: "done"}}
	conv := &Conversation{Key: "sid:w", Chan: ch, Seen: normalizeMessages(msgs), OfferedSpecs: eager}
	e.convs[conv.Key] = conv
	var prompts []string
	rt.stdin = promptWriter(func(b []byte) (int, error) {
		var req struct {
			Params struct {
				SessionID string
				Prompt    []struct{ Text string }
			}
		}
		if err := json.Unmarshal(b, &req); err != nil || req.Params.SessionID != "warm" {
			t.Fatalf("unexpected ACP request: %v", err)
		}
		var prompt strings.Builder
		for _, block := range req.Params.Prompt {
			prompt.WriteString(block.Text)
		}
		prompts = append(prompts, prompt.String())
		ch.turnActive.Store(false)
		ch.Events <- ACPEvent{Kind: "end"}
		return len(b), nil
	})
	extra := append(base, OpenAITool{Function: OpenAIFunction{Name: "late", Description: "late_schema"}})
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	for _, tools := range [][]OpenAITool{extra, extra, base, extra} {
		msgs = append(msgs, ChatMessage{Role: "user", Content: "next"})
		r, err := e.Complete(ctx, CompletionRequest{SessionID: "w", Messages: msgs, Tools: tools}, nil)
		if err != nil {
			t.Fatal(err)
		}
		msgs = append(msgs, ChatMessage{Role: "assistant", Content: r.Text})
		ch.turnActive.Store(true)
		_, err = e.handleMCPCall("warm", batchToolName, map[string]any{"calls": []any{map[string]any{"tool": "late"}}})
		if (err == nil) != (len(tools) == 3) {
			t.Fatal("wrong per-turn tool allowlist")
		}
		if err == nil {
			(<-ch.Events).Call.Answer("ok", false)
		}
		ch.turnActive.Store(false)
	}
	if len(prompts) != 4 || !strings.Contains(prompts[0], "late_schema") || prompts[1] != "next" || !strings.Contains(prompts[2], "Unavailable") || prompts[0] != prompts[3] || e.replayParts != 0 {
		t.Fatalf("unexpected catalog deltas: %.300s", prompts)
	}
	list := bridge.listTools()
	if len(list) != 3 || list[0].Name != "a" || list[1].Name != batchToolName || list[2].Name != "z" {
		t.Fatal("unstable MCP prefix")
	}
}

func TestCacheDivergenceAndOversizedTool(t *testing.T) {
	plain := ChatMessage{Role: "user", Content: "hello"}
	parts := ChatMessage{Role: "user", Content: []any{map[string]any{"type": "text", "text": "hello"}}}
	if messageFingerprint(plain) != messageFingerprint(parts) {
		t.Fatal("equivalent text caused cache miss")
	}
	call := OpenAIToolCall{ID: "a", Function: OpenAIToolCallFunc{Name: "read", Arguments: "{}"}}
	msgs := []ChatMessage{{Role: "assistant", Content: "before", ToolCalls: []OpenAIToolCall{call}}}
	seen := normalizeMessages(msgs)
	msgs[0].Content = "after"
	if isPrefix(seen, normalizeMessages(msgs)) {
		t.Fatal("edited assistant reused")
	}
	msgs[0].Content = "before"
	msgs[0].ToolCalls[0].Function.Arguments = "{\"file\":1}"
	if isPrefix(seen, normalizeMessages(msgs)) {
		t.Fatal("changed arguments reused")
	}
	msgs[0].ToolCalls[0].Function.Arguments = `{"nested":{"b":1,"a":2}}`
	seen = normalizeMessages(msgs)
	msgs[0].ToolCalls[0].Function.Arguments = `{"nested": {"a":2, "b":1}}`
	if !isPrefix(seen, normalizeMessages(msgs)) {
		t.Fatal("equivalent arguments caused cache miss")
	}
	h := newHeldCall("s", "read", false, []SubCall{{ID: "a"}})
	conv := &Conversation{Held: []*HeldCall{h}}
	e := newEngine(EngineConfig{}, newMCPBridge("test", false))
	rest := []ChatMessage{{Role: "tool", ToolCallID: "a", Content: strings.Repeat("t", maxMCPOutputBytes)}, {Role: "user", Content: "new request"}}
	if e.resolveHeld(conv, rest, "") || len(h.answerCh) != 0 {
		t.Fatal("released clipped tool output instead of replaying")
	}
}
