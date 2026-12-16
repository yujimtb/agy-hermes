package main

import (
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"sort"
	"strings"
	"syscall"
	"time"
)

type DaemonInfo struct {
	PID     int    `json:"pid"`
	Port    int    `json:"port"`
	Token   string `json:"token"`
	Version string `json:"version"`
}

func defaultStateDir() string {
	if d := strings.TrimSpace(os.Getenv("AGY_HERMES_STATE_DIR")); d != "" {
		return d
	}
	home, _ := os.UserHomeDir()
	return filepath.Join(home, ".agy-hermes")
}

func daemonInfoPath(stateDir string) string {
	return filepath.Join(stateDir, "daemon.json")
}

func daemonLockPath(stateDir string) string {
	return filepath.Join(stateDir, "daemon.lock")
}

func runServe() error {
	stateDir := defaultStateDir()
	if err := os.MkdirAll(stateDir, 0o700); err != nil {
		return err
	}
	sweepStaleGeminiDirs()

	// Single-daemon guarantee (prevents multiple agy processes / auto-resume collisions).
	lockFile, err := os.OpenFile(daemonLockPath(stateDir), os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return fmt.Errorf("open daemon lock: %w", err)
	}
	defer lockFile.Close()
	if !tryFileLock(lockFile) {
		return errors.New("another agy-hermes daemon is already running")
	}
	defer unlockFile(lockFile)

	token := randHex(16)
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return err
	}
	port := ln.Addr().(*net.TCPAddr).Port

	batchEnable := strings.TrimSpace(os.Getenv("AGY_HERMES_BATCH")) != "0"
	auth := strings.TrimSpace(os.Getenv("HERMES_AGY_AUTH"))
	if auth == "" {
		auth = "oauth"
	}

	bridge := newMCPBridge(token, batchEnable)
	eng := newEngine(EngineConfig{
		StateDir:       stateDir,
		Auth:           auth,
		MCPURL:         fmt.Sprintf("http://127.0.0.1:%d/mcp", port),
		MCPToken:       token,
		ContextClamp:   envInt("AGY_HERMES_CONTEXT_CLAMP", defaultContextClamp),
		BatchEnable:    batchEnable,
		IOWarnMBPerMin: int64(envInt("AGY_HERMES_IO_WARN_MB_PER_MIN", 500)),
		DisableAutoUpd: strings.TrimSpace(os.Getenv("AGY_HERMES_DISABLE_AUTO_UPDATE")) == "1",
		WireLogPath:    strings.TrimSpace(os.Getenv("HERMES_AGY_WIRE_LOG")),
	}, bridge)

	mux := http.NewServeMux()
	srv := &http.Server{
		Handler:           mux,
		ReadHeaderTimeout: 30 * time.Second,
	}

	shutdownCh := make(chan struct{}, 1)
	registerHandlers(mux, eng, bridge, token, func() {
		select {
		case shutdownCh <- struct{}{}:
		default:
		}
	})

	info := DaemonInfo{PID: os.Getpid(), Port: port, Token: token, Version: appVersion}
	infoBytes, _ := json.MarshalIndent(info, "", "  ")
	tmpInfo := daemonInfoPath(stateDir) + ".tmp"
	if err := os.WriteFile(tmpInfo, infoBytes, 0o600); err != nil {
		return err
	}
	if err := os.Rename(tmpInfo, daemonInfoPath(stateDir)); err != nil {
		return err
	}
	defer os.Remove(daemonInfoPath(stateDir))

	log.Printf("agy-hermes daemon v%s listening on 127.0.0.1:%d (auth=%s, clamp=%d, batch=%v)",
		appVersion, port, auth, eng.EffectiveContext(), batchEnable)

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)

	errCh := make(chan error, 1)
	go func() {
		if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
			errCh <- err
		}
		close(errCh)
	}()

	select {
	case err := <-errCh:
		eng.Close()
		return err
	case <-sigCh:
		log.Printf("agy-hermes: signal received, shutting down")
	case <-shutdownCh:
		log.Printf("agy-hermes: shutdown requested via API")
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_ = srv.Shutdown(ctx)
	eng.Close()
	return nil
}

func runStop() error {
	stateDir := defaultStateDir()
	data, err := os.ReadFile(daemonInfoPath(stateDir))
	if err != nil {
		return fmt.Errorf("no running daemon found (%w)", err)
	}
	var info DaemonInfo
	if err := json.Unmarshal(data, &info); err != nil {
		return err
	}
	req, _ := http.NewRequest(http.MethodPost, fmt.Sprintf("http://127.0.0.1:%d/shutdown", info.Port), nil)
	req.Header.Set("Authorization", "Bearer "+info.Token)
	resp, err := (&http.Client{Timeout: 5 * time.Second}).Do(req)
	if err != nil {
		return err
	}
	_ = resp.Body.Close()
	for i := 0; i < 30; i++ {
		if _, err := os.Stat(daemonInfoPath(stateDir)); os.IsNotExist(err) {
			break
		}
		time.Sleep(100 * time.Millisecond)
	}
	fmt.Printf("Stopped agy-hermes daemon (pid=%d, port=%d)\n", info.PID, info.Port)
	return nil
}

func registerHandlers(mux *http.ServeMux, eng *Engine, bridge *MCPBridge, token string, onShutdown func()) {
	checkAuth := func(r *http.Request) bool {
		got := strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ")
		return len(got) > 0 && subtle.ConstantTimeCompare([]byte(got), []byte(token)) == 1
	}

	mux.Handle("/mcp", bridge)

	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, eng.RuntimeStatus())
	})

	mux.HandleFunc("/shutdown", func(w http.ResponseWriter, r *http.Request) {
		if !checkAuth(r) {
			writeOpenAIError(w, http.StatusUnauthorized, "unauthorized", "authentication_error", "")
			return
		}
		writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
		if onShutdown != nil {
			go onShutdown()
		}
	})

	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		if !checkAuth(r) {
			writeOpenAIError(w, http.StatusUnauthorized, "unauthorized", "authentication_error", "")
			return
		}
		models := eng.Models()
		ctxLen := eng.EffectiveContext()
		items := make([]map[string]any, 0, len(models))
		for _, m := range models {
			items = append(items, map[string]any{
				"id":             m.ID,
				"object":         "model",
				"owned_by":       "google-antigravity",
				"name":           m.Name,
				"context_length": ctxLen,
				"efforts":        m.Efforts,
			})
		}
		writeJSON(w, http.StatusOK, map[string]any{"object": "list", "data": items})
	})

	mux.HandleFunc("/v1/usage", func(w http.ResponseWriter, r *http.Request) {
		if !checkAuth(r) {
			writeOpenAIError(w, http.StatusUnauthorized, "unauthorized", "authentication_error", "")
			return
		}
		raw, err := fetchCLIUsageJSON(eng.cfg.AgyPath)
		if err != nil {
			writeOpenAIError(w, http.StatusBadGateway, err.Error(), "server_error", "")
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(raw)
	})

	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		if !checkAuth(r) {
			writeOpenAIError(w, http.StatusUnauthorized, "unauthorized", "authentication_error", "")
			return
		}
		if r.Method != http.MethodPost {
			writeOpenAIError(w, http.StatusMethodNotAllowed, "method not allowed", "invalid_request_error", "")
			return
		}
		body, err := io.ReadAll(io.LimitReader(r.Body, 32<<20))
		if err != nil {
			writeOpenAIError(w, http.StatusBadRequest, "failed to read body", "invalid_request_error", "")
			return
		}
		var req CompletionRequest
		if err := json.Unmarshal(body, &req); err != nil {
			writeOpenAIError(w, http.StatusBadRequest, fmt.Sprintf("invalid JSON: %v", err), "invalid_request_error", "")
			return
		}

		if req.Stream {
			handleStreamCompletion(w, r, eng, req)
			return
		}
		res, err := eng.Complete(r.Context(), req, nil)
		if err != nil {
			writeCompletionError(w, err)
			return
		}
		writeJSON(w, http.StatusOK, formatSyncCompletion(res))
	})
}

func handleStreamCompletion(w http.ResponseWriter, r *http.Request, eng *Engine, req CompletionRequest) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		writeOpenAIError(w, http.StatusInternalServerError, "streaming unsupported", "server_error", "")
		return
	}
	chatID := "chatcmpl-" + randHex(8)
	created := time.Now().Unix()
	headersSent := false

	sendSSE := func(payload any) {
		if !headersSent {
			w.Header().Set("Content-Type", "text/event-stream")
			w.Header().Set("Cache-Control", "no-cache")
			w.Header().Set("Connection", "keep-alive")
			w.WriteHeader(http.StatusOK)
			headersSent = true
		}
		b, _ := json.Marshal(payload)
		_, _ = fmt.Fprintf(w, "data: %s\n\n", b)
		flusher.Flush()
	}

	res, err := eng.Complete(r.Context(), req, func(kind, text string) {
		delta := map[string]any{"role": "assistant"}
		if kind == "text" {
			delta["content"] = text
		} else {
			delta["reasoning_content"] = text
			delta["reasoning"] = text
		}
		sendSSE(map[string]any{
			"id":      chatID,
			"object":  "chat.completion.chunk",
			"created": created,
			"model":   req.Model,
			"choices": []map[string]any{{"index": 0, "delta": delta, "finish_reason": nil}},
		})
	})
	if err != nil {
		if !headersSent {
			writeCompletionError(w, err)
		} else {
			sendSSE(map[string]any{"error": map[string]any{"message": err.Error()}})
			_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
			flusher.Flush()
		}
		return
	}

	// Emit tool_calls delta (if any) + finish_reason.
	delta := map[string]any{}
	if len(res.ToolCalls) > 0 {
		tcs := make([]map[string]any, 0, len(res.ToolCalls))
		for i, tc := range res.ToolCalls {
			tcs = append(tcs, map[string]any{
				"index": i,
				"id":    tc.ID,
				"type":  "function",
				"function": map[string]any{
					"name":      tc.Function.Name,
					"arguments": tc.Function.Arguments,
				},
			})
		}
		delta["tool_calls"] = tcs
	}
	sendSSE(map[string]any{
		"id":      chatID,
		"object":  "chat.completion.chunk",
		"created": created,
		"model":   res.Model,
		"choices": []map[string]any{{"index": 0, "delta": delta, "finish_reason": res.FinishReason}},
	})
	// Final usage chunk (OpenAI include_usage convention).
	sendSSE(map[string]any{
		"id":      chatID,
		"object":  "chat.completion.chunk",
		"created": created,
		"model":   res.Model,
		"choices": []any{},
		"usage":   formatUsage(res.Usage),
	})
	_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	flusher.Flush()
}

func formatSyncCompletion(res *CompletionResult) map[string]any {
	msg := map[string]any{
		"role":    "assistant",
		"content": res.Text,
	}
	if res.Reasoning != "" {
		msg["reasoning_content"] = res.Reasoning
		msg["reasoning"] = res.Reasoning
	}
	if len(res.ToolCalls) > 0 {
		msg["tool_calls"] = res.ToolCalls
		if res.Text == "" {
			msg["content"] = nil
		}
	}
	return map[string]any{
		"id":      "chatcmpl-" + randHex(8),
		"object":  "chat.completion",
		"created": time.Now().Unix(),
		"model":   res.Model,
		"choices": []map[string]any{{
			"index":         0,
			"message":       msg,
			"finish_reason": res.FinishReason,
		}},
		"usage": formatUsage(res.Usage),
	}
}

func formatUsage(u TurnUsage) map[string]any {
	out := map[string]any{
		"prompt_tokens":     u.PromptTokens,
		"completion_tokens": u.CompletionTokens,
		"total_tokens":      u.TotalTokens,
	}
	if u.CachedTokens > 0 {
		out["prompt_tokens_details"] = map[string]any{"cached_tokens": u.CachedTokens}
	}
	if u.ReasoningTokens > 0 {
		out["completion_tokens_details"] = map[string]any{"reasoning_tokens": u.ReasoningTokens}
	}
	return out
}

func writeCompletionError(w http.ResponseWriter, err error) {
	var ctxErr *ContextOverflowError
	if errors.As(err, &ctxErr) {
		writeOpenAIError(w, http.StatusBadRequest, ctxErr.Error(), "invalid_request_error", "context_length_exceeded")
		return
	}
	low := strings.ToLower(err.Error())
	if strings.Contains(low, "429") || strings.Contains(low, "resource_exhausted") || strings.Contains(low, "quota") {
		writeOpenAIError(w, http.StatusTooManyRequests, err.Error(), "rate_limit_error", "rate_limit_exceeded")
		return
	}
	writeOpenAIError(w, http.StatusBadGateway, err.Error(), "server_error", "")
}

func writeOpenAIError(w http.ResponseWriter, status int, msg, errType, code string) {
	errObj := map[string]any{"message": msg, "type": errType}
	if code != "" {
		errObj["code"] = code
	}
	writeJSON(w, status, map[string]any{"error": errObj})
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	data, _ := json.Marshal(v)
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(data)
}

func fetchCLIModels(agyPath string) []ModelInfo {
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, resolveAgyBinary(agyPath), "models")
	configureChildCmd(cmd)
	out, err := cmd.Output()
	if err != nil {
		return nil
	}
	levels := map[string][]string{}
	names := map[string]string{}
	for _, line := range strings.Split(string(out), "\n") {
		line = strings.TrimSpace(line)
		if !strings.Contains(line, "\t") {
			continue
		}
		id, label, _ := strings.Cut(line, "\t")
		id = strings.TrimSpace(id)
		if id == "" {
			continue
		}
		base, lv := splitModelEffort(id)
		if _, ok := levels[base]; !ok {
			levels[base] = []string{}
		}
		if lv != "" {
			levels[base] = append(levels[base], lv)
		}
		names[base] = strings.Split(strings.TrimSpace(label), " (")[0]
	}
	models := make([]ModelInfo, 0, len(levels))
	for base, effs := range levels {
		sort.Slice(effs, func(i, j int) bool {
			return indexOf(effortLadder, effs[i]) < indexOf(effortLadder, effs[j])
		})
		models = append(models, ModelInfo{ID: base, Name: names[base], Efforts: effs})
	}
	sort.Slice(models, func(i, j int) bool { return models[i].ID < models[j].ID })
	return models
}

func fetchCLIUsageJSON(agyPath string) ([]byte, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, resolveAgyBinary(agyPath), "usage", "--json")
	configureChildCmd(cmd)
	return cmd.Output()
}
