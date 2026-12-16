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
}
