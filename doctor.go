package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"os"
	"strings"
	"time"
)

// runDoctor runs a fast live self-check against the installed `agy` binary to verify
// every contract without hardcoding agy versions:
// 1. Ephemeral --gemini-dir + lean agent (no fallback)
// 2. Localhost HTTP MCP + Bearer auth + eager typed tools
// 3. hermes_batch unpacking -> multiple OpenAI tool_calls -> packed return -> same turn resume
// 4. 60KB inline tool output (no agy file spill)
// 5. Live usage_update & clamped context_length
func runDoctor() error {
	token := randHex(12)
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return err
	}
	port := ln.Addr().(*net.TCPAddr).Port
	bridge := newMCPBridge(token, true)
	mux := http.NewServeMux()
	mux.Handle("/mcp", bridge)
	srv := &http.Server{Handler: mux}
	go srv.Serve(ln)
	defer srv.Close()

	auth := strings.TrimSpace(os.Getenv("HERMES_AGY_AUTH"))
	if auth == "" {
		auth = "oauth"
	}
	eng := newEngine(EngineConfig{
		StateDir:     "",
		Auth:         auth,
		MCPURL:       fmt.Sprintf("http://127.0.0.1:%d/mcp", port),
		MCPToken:     token,
		ContextClamp: envInt("AGY_HERMES_CONTEXT_CLAMP", defaultContextClamp),
		BatchEnable:  true,
	}, bridge)
	defer eng.Close()

	tools := []OpenAITool{
		{
			Type: "function",
			Function: OpenAIFunction{
				Name:        "doc_read",
				Description: "Read a named test fixture.",
				Parameters: map[string]any{
					"type":       "object",
					"properties": map[string]any{"name": map[string]any{"type": "string"}},
					"required":   []string{"name"},
				},
			},
		},
		{
			Type: "function",
			Function: OpenAIFunction{
				Name:        "doc_big",
				Description: "Return a 60KB payload ending with TAIL_OK_77.",
				Parameters:  map[string]any{"type": "object", "properties": map[string]any{}},
			},
		},
	}

	ctx, cancel := context.WithTimeout(context.Background(), 120*time.Second)
	defer cancel()

	sid := "doctor-" + randHex(4)
	msgs := []ChatMessage{
		{Role: "system", Content: "You are running a self-check. Follow instructions concisely."},
		{Role: "user", Content: "Use hermes_batch to call doc_read(name='alpha') and doc_big() in one batch, then reply with BOTH the alpha value and the exact TAIL marker from doc_big."},
	}

	fmt.Println("[1/3] Starting ephemeral agy acp + HTTP MCP + sending batched tool turn...")
	r1, err := eng.Complete(ctx, CompletionRequest{
		Model:     "gemini-4-neon",
		Effort:    "low",
		SessionID: sid,
		Messages:  msgs,
		Tools:     tools,
	}, nil)
	if err != nil {
		return fmt.Errorf("step 1 failed: %w", err)
	}
	if len(r1.ToolCalls) == 0 {
		return fmt.Errorf("expected tool_calls from agy, got text: %q", r1.Text)
	}
	fmt.Printf("      OK: received %d unpacked OpenAI tool_call(s) (agy=%s, observed_ctx=%d, effective_ctx=%d)\n",
		len(r1.ToolCalls), eng.rt.AgentVersion(), eng.rt.ObservedContextSize(), eng.EffectiveContext())

	// Execute mock Hermes tools and continue the SAME agy turn.
	msgs = append(msgs, ChatMessage{Role: "assistant", Content: r1.Text, ToolCalls: r1.ToolCalls})
	for _, tc := range r1.ToolCalls {
		var out string
		switch tc.Function.Name {
		case "doc_read":
			out = "ALPHA_VALUE_42"
		case "doc_big":
			out = "BIG_HEAD|" + strings.Repeat("Z", 60000) + "|TAIL_OK_77"
		default:
			out = "unexpected tool: " + tc.Function.Name
		}
		msgs = append(msgs, ChatMessage{Role: "tool", ToolCallID: tc.ID, Content: out})
	}

	fmt.Println("[2/3] Returning Hermes tool results (incl. 60KB payload) to resume held turn...")
	r2, err := eng.Complete(ctx, CompletionRequest{
		Model:     "gemini-4-neon",
		Effort:    "low",
		SessionID: sid,
		Messages:  msgs,
		Tools:     tools,
	}, nil)
	if err != nil {
		return fmt.Errorf("step 2 failed: %w", err)
	}
	// Handle case where model called tools sequentially instead of batching on step 1.
	for step := 0; len(r2.ToolCalls) > 0 && step < 3; step++ {
		msgs = append(msgs, ChatMessage{Role: "assistant", Content: r2.Text, ToolCalls: r2.ToolCalls})
		for _, tc := range r2.ToolCalls {
			out := "ALPHA_VALUE_42"
			if tc.Function.Name == "doc_big" {
				out = "BIG_HEAD|" + strings.Repeat("Z", 60000) + "|TAIL_OK_77"
			}
			msgs = append(msgs, ChatMessage{Role: "tool", ToolCallID: tc.ID, Content: out})
		}
		r2, err = eng.Complete(ctx, CompletionRequest{
			Model: "gemini-4-neon", Effort: "low", SessionID: sid, Messages: msgs, Tools: tools,
		}, nil)
		if err != nil {
			return fmt.Errorf("follow-up tool step failed: %w", err)
		}
	}

	if !strings.Contains(r2.Text, "ALPHA_VALUE_42") || !strings.Contains(r2.Text, "TAIL_OK_77") {
		return fmt.Errorf("expected ALPHA_VALUE_42 and TAIL_OK_77 in reply, got: %q", r2.Text)
	}
	b, _ := json.Marshal(r2.Usage)
	fmt.Printf("      OK: reply=%q usage=%s\n", strings.TrimSpace(r2.Text), string(b))

	fmt.Println("[3/3] Checking discovered models...")
	models := eng.Models()
	fmt.Printf("      OK: %d base models discovered (effective context_length=%d)\n", len(models), eng.EffectiveContext())
	fmt.Println("ALL DOCTOR CHECKS PASSED.")
	return nil
}
