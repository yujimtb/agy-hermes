package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const (
	agentName         = "agy-hermes-lean"
	fallbackMark      = "not found, falling back to default"
	metaSessionKey    = "antigravity.google/conversation_id"
	mcpMaxOutputBytes = 262144
	ephemeralPrefix   = ".gemini-agy-hermes-"
)

var (
	effortLadder = []string{"low", "medium", "high", "xhigh", "max"}
	effortAlias  = map[string]string{"none": "low", "minimal": "low", "ultra": "max"}
	// Residual meta-tools agy 1.5.x may expose even with tools: []
	residualAgyTools = []string{"call_mcp_tool", "list_resources", "read_resource", "manage_task"}
)

const leanAgentBody = "You are the language model behind Hermes, an agent harness. " +
	"Hermes sends its own instructions, conversation history, and tools. " +
	"Follow Hermes' instructions as your system prompt. " +
	"Your tools are Hermes' tools; Hermes executes them and may ask the user for approval, so calls can take minutes or be refused. " +
	"Do not invent tool results."

// ACPEvent is delivered to a SessionChannel's event queue during a turn.
type ACPEvent struct {
	Kind   string         // "update", "call", "end"
	Update map[string]any // for Kind == "update"
	Call   *HeldCall      // for Kind == "call"
	EndMsg map[string]any // for Kind == "end"
}

type SessionChannel struct {
	SID        string
	Events     chan ACPEvent
	ModelID    string
	turnActive atomic.Bool
}

type ModelInfo struct {
	ID      string   `json:"id"`
	Name    string   `json:"name"`
	Efforts []string `json:"efforts,omitempty"`
}

type AgyConfig struct {
	Auth           string // "oauth" or "api-key"
	AgyPath        string
	MCPURL         string
	MCPToken       string
	EagerTools     map[string]MCPToolSpec
	IOWarnMBPerMin int64
	DisableAutoUpd bool
	WireLogPath    string
}

type AgyRuntime struct {
	cfg           AgyConfig
	bridge        *MCPBridge
	ephemeralName string
	ephemeralDir  string
	workDir       string
	logFile       string
	cmd           *exec.Cmd
	stdin         io.WriteCloser
	guard         *procGuard

	writeMu sync.Mutex
	nextID  atomic.Int64

	pendingMu sync.Mutex
	pending   map[int64]chan map[string]any
	prompts   map[int64]*SessionChannel

	chanMu   sync.RWMutex
	channels map[string]*SessionChannel

	metaMu           sync.RWMutex
	agentVersion     string
	imageInput       bool
	levels           map[string][]string // base model -> efforts
	modelNames       map[string]string
	defaultModel     string
	observedCtxSize  int
	fallbackDetected bool
	logOffset        int64

	closed        atomic.Bool
	recycleOnIdle atomic.Bool
	ioStopCh      chan struct{}

	wireMu   sync.Mutex
	wireFile *os.File
}

func resolveAgyBinary(override string) string {
	for _, v := range []string{override, os.Getenv("HERMES_AGY_COMMAND"), os.Getenv("AGY_CLI_PATH")} {
		if s := strings.TrimSpace(v); s != "" {
			return s
		}
	}
	if p, err := exec.LookPath("agy"); err == nil {
		return p
	}
	if localApp := os.Getenv("LOCALAPPDATA"); localApp != "" {
		cand := filepath.Join(localApp, "agy", "bin", "agy.exe")
		if _, err := os.Stat(cand); err == nil {
			return cand
		}
	}
	return "agy"
}

// sweepStaleGeminiDirs removes leftover ephemeral dirs from crashed daemons.
func sweepStaleGeminiDirs() {
	home, err := os.UserHomeDir()
	if err != nil {
		return
	}
	entries, err := os.ReadDir(home)
	if err != nil {
		return
	}
	for _, e := range entries {
		if !e.IsDir() || !strings.HasPrefix(e.Name(), ephemeralPrefix) {
			continue
		}
		rest := strings.TrimPrefix(e.Name(), ephemeralPrefix)
		parts := strings.SplitN(rest, "-", 2)
		if len(parts) < 1 {
			continue
		}
		pid, err := strconv.Atoi(parts[0])
		if err != nil || pid == os.Getpid() || isProcessAlive(pid) {
			continue
		}
		_ = os.RemoveAll(filepath.Join(home, e.Name()))
	}
}

func startAgyRuntime(cfg AgyConfig, bridge *MCPBridge) (*AgyRuntime, error) {
	if cfg.Auth == "" {
		cfg.Auth = "oauth"
	}
	if cfg.Auth != "oauth" && cfg.Auth != "api-key" {
		return nil, fmt.Errorf("invalid auth %q (want oauth or api-key)", cfg.Auth)
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return nil, fmt.Errorf("home dir: %w", err)
	}
	ephName := fmt.Sprintf("%s%d-%s", ephemeralPrefix, os.Getpid(), randHex(4))
	ephDir := filepath.Join(home, ephName)
	workDir := filepath.Join(ephDir, "scratch")
	logDir := filepath.Join(ephDir, "antigravity-cli", "log")
	if err := os.MkdirAll(workDir, 0o700); err != nil {
		return nil, err
	}
	if err := os.MkdirAll(logDir, 0o700); err != nil {
		return nil, err
	}

	rt := &AgyRuntime{
		cfg:           cfg,
		bridge:        bridge,
		ephemeralName: ephName,
		ephemeralDir:  ephDir,
		workDir:       workDir,
		logFile:       filepath.Join(logDir, "agy-acp.log"),
		pending:       map[int64]chan map[string]any{},
		prompts:       map[int64]*SessionChannel{},
		channels:      map[string]*SessionChannel{},
		levels:        map[string][]string{},
		modelNames:    map[string]string{},
		ioStopCh:      make(chan struct{}),
	}
	if cfg.WireLogPath != "" {
		if f, err := os.OpenFile(cfg.WireLogPath, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600); err == nil {
			rt.wireFile = f
		}
	}
	if err := rt.start(); err != nil {
		rt.Close()
		return nil, err
	}
	return rt, nil
}

func (rt *AgyRuntime) start() error {
	if rt.cfg.Auth == "oauth" && runtime.GOOS == "linux" {
		rt.shareLinuxOAuthFiles()
	}
	if err := rt.writeLeanAgent(); err != nil {
		return err
	}
	if err := rt.writeHooksConfig(); err != nil {
		return err
	}
	if err := rt.writeMCPConfig(); err != nil {
		return err
	}

	env := cleanChildEnv(rt.cfg)
	agyBin := resolveAgyBinary(rt.cfg.AgyPath)
	args := []string{
		"acp",
		"--disable-telemetry",
		"--gemini-dir", rt.ephemeralName,
		"--agent", agentName,
		"--log-file", rt.logFile,
	}
	cmd := exec.Command(agyBin, args...)
	cmd.Dir = rt.workDir
	cmd.Env = env
	configureChildCmd(cmd)

	stdin, err := cmd.StdinPipe()
	if err != nil {
		return err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	stderr, err := cmd.StderrPipe()
	if err != nil {
		return err
	}

	rt.bridge.ResetListWait()

	log.Printf("agy-hermes: starting %s %s", agyBin, strings.Join(args, " "))
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("start agy: %w", err)
	}
	rt.cmd = cmd
	rt.stdin = stdin
	if guard, err := attachChildGuard(cmd.Process.Pid); err == nil {
		rt.guard = guard
	} else {
		log.Printf("agy-hermes: proc guard unavailable: %v", err)
	}

	go rt.readLoop(stdout)
	go rt.stderrLoop(stderr)
	go rt.ioWatchdogLoop()

	if err := rt.initialize(); err != nil {
		return err
	}
	// Wait until agy actually lists our HTTP MCP tools so we know mcp_config.json loaded.
	select {
	case <-rt.bridge.ListedChan():
		return nil
	case <-time.After(45 * time.Second):
		return fmt.Errorf("agy did not list MCP tools within 45s (log: %s)", rt.logFile)
	}
}

func cleanChildEnv(cfg AgyConfig) []string {
	var out []string
	for _, kv := range os.Environ() {
		k, _, _ := strings.Cut(kv, "=")
		ku := strings.ToUpper(k)
		if cfg.Auth == "oauth" && (ku == "GEMINI_API_KEY" || ku == "GOOGLE_API_KEY" || ku == "AGY_ADC_AUTH") {
			continue
		}
		out = append(out, kv)
	}
	if cfg.DisableAutoUpd {
		out = append(out, "AGY_CLI_DISABLE_AUTO_UPDATE=true")
	}
	return out
}

func (rt *AgyRuntime) shareLinuxOAuthFiles() {
	home, err := os.UserHomeDir()
	if err != nil {
		return
	}
	srcDir := filepath.Join(home, ".gemini", "antigravity-cli")
	dstDir := filepath.Join(rt.ephemeralDir, "antigravity-cli")
	_ = os.MkdirAll(dstDir, 0o700)
	for _, name := range []string{"antigravity-oauth-token", "jetski-standalone-oauth-token"} {
		src := filepath.Join(srcDir, name)
		if _, err := os.Stat(src); err != nil {
			continue
		}
		dst := filepath.Join(dstDir, name)
		if err := os.Symlink(src, dst); err != nil {
			_ = os.Link(src, dst)
		}
	}
}

func (rt *AgyRuntime) writeLeanAgent() error {
	dir := filepath.Join(rt.ephemeralDir, "agents")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	content := fmt.Sprintf("---\nname: %s\ndescription: Hermes model backend; tools served over MCP.\nexcludeDefaultComponents: true\ntools: []\n---\n%s\n",
		agentName, leanAgentBody)
	return os.WriteFile(filepath.Join(dir, agentName+".md"), []byte(content), 0o600)
}

func (rt *AgyRuntime) writeHooksConfig() error {
	dir := filepath.Join(rt.ephemeralDir, "config")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	selfExe, err := os.Executable()
	if err != nil {
		return err
	}
	denyLog := filepath.Join(dir, "hook-denied.jsonl")
	cmdLine := fmt.Sprintf(`"%s" hook %s "%s"`, selfExe, toolPrefix, denyLog)
	cfg := map[string]any{
		"agy-hermes-lockdown": map[string]any{
			"enabled": true,
			"PreToolUse": []map[string]any{
				{
					"matcher": "*",
					"hooks": []map[string]any{
						{"type": "command", "command": cmdLine, "timeout": 10},
					},
				},
			},
		},
	}
	data, _ := json.MarshalIndent(cfg, "", "  ")
	return os.WriteFile(filepath.Join(dir, "hooks.json"), data, 0o600)
}

func (rt *AgyRuntime) writeMCPConfig() error {
	dir := filepath.Join(rt.ephemeralDir, "config")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	eagerMap := make(map[string]any, len(rt.cfg.EagerTools)+1)
	for name := range rt.cfg.EagerTools {
		eagerMap[name] = map[string]any{"eager": true}
	}
	if rt.bridge.batchEnable {
		eagerMap[batchToolName] = map[string]any{"eager": true}
	}
	cfg := map[string]any{
		"mcpServers": map[string]any{
			serverName: map[string]any{
				"url":            rt.cfg.MCPURL,
				"headers":        map[string]string{"Authorization": "Bearer " + rt.cfg.MCPToken},
				"timeoutSeconds": -1,
				"tools":          eagerMap,
			},
		},
	}
	data, _ := json.MarshalIndent(cfg, "", "  ")
	return os.WriteFile(filepath.Join(dir, "mcp_config.json"), data, 0o600)
}

func (rt *AgyRuntime) logWire(dir string, raw []byte) {
	if rt.wireFile == nil {
		return
	}
	rt.wireMu.Lock()
	defer rt.wireMu.Unlock()
	fmt.Fprintf(rt.wireFile, "%.3f %s %s\n", float64(time.Now().UnixMilli())/1000.0, dir, strings.TrimSpace(string(raw)))
}

func (rt *AgyRuntime) writeJSON(v any) error {
	data, err := json.Marshal(v)
	if err != nil {
		return err
	}
	rt.logWire(">>", data)
	rt.writeMu.Lock()
	defer rt.writeMu.Unlock()
	if rt.closed.Load() || rt.stdin == nil {
		return errors.New("agy runtime closed")
	}
	_, err = rt.stdin.Write(append(data, '\n'))
	return err
}

func (rt *AgyRuntime) request(ctx context.Context, method string, params any) (map[string]any, error) {
	id := rt.nextID.Add(1)
	ch := make(chan map[string]any, 1)
	rt.pendingMu.Lock()
	if rt.closed.Load() {
		rt.pendingMu.Unlock()
		return nil, fmt.Errorf("agy not running (%s)", method)
	}
	rt.pending[id] = ch
	rt.pendingMu.Unlock()
	defer func() {
		rt.pendingMu.Lock()
		delete(rt.pending, id)
		rt.pendingMu.Unlock()
	}()

	if err := rt.writeJSON(map[string]any{
		"jsonrpc": "2.0",
		"id":      id,
		"method":  method,
		"params":  params,
	}); err != nil {
		return nil, err
	}
	select {
	case resp := <-ch:
		if errObj, ok := resp["error"]; ok && errObj != nil {
			return nil, fmt.Errorf("agy %s: %v", method, formatRPCError(errObj))
		}
		res, _ := resp["result"].(map[string]any)
		if res == nil {
			res = map[string]any{}
		}
		return res, nil
	case <-ctx.Done():
		return nil, fmt.Errorf("agy %s timed out/cancelled: %w", method, ctx.Err())
	}
}

func (rt *AgyRuntime) notify(method string, params any) error {
	return rt.writeJSON(map[string]any{
		"jsonrpc": "2.0",
		"method":  method,
		"params":  params,
	})
}

func formatRPCError(e any) string {
	if m, ok := e.(map[string]any); ok {
		if msg, ok := m["message"].(string); ok && msg != "" {
			return msg
		}
	}
	b, _ := json.Marshal(e)
	return string(b)
}

func (rt *AgyRuntime) readLoop(r io.Reader) {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 64*1024), 16*1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		rt.logWire("<<", []byte(line))
		var msg map[string]any
		if err := json.Unmarshal([]byte(line), &msg); err != nil {
			continue
		}
		_, hasID := msg["id"]
		_, hasMethod := msg["method"]
		_, hasResult := msg["result"]
		_, hasError := msg["error"]

		if hasID && (hasResult || hasError) {
			id := int64(asFloat(msg["id"]))
			rt.pendingMu.Lock()
			ch, isReq := rt.pending[id]
			pChan, isPrompt := rt.prompts[id]
			if isPrompt {
				delete(rt.prompts, id)
			}
			rt.pendingMu.Unlock()
			if isReq {
				select {
				case ch <- msg:
				default:
				}
			} else if isPrompt && pChan != nil {
				pChan.turnActive.Store(false)
				pChan.Events <- ACPEvent{Kind: "end", EndMsg: msg}
			}
		} else if hasID && hasMethod {
			rt.answerAgentRequest(msg)
		} else if method, _ := msg["method"].(string); method == "session/update" {
			params, _ := msg["params"].(map[string]any)
			sid, _ := params["sessionId"].(string)
			rt.observeUpdateMeta(params)
			rt.chanMu.RLock()
			ch := rt.channels[sid]
			rt.chanMu.RUnlock()
			if ch != nil {
				ch.Events <- ACPEvent{Kind: "update", Update: params}
			}
		}
	}
	rt.closed.Store(true)
	rt.failAllPending("agy exited")
}

func (rt *AgyRuntime) stderrLoop(r io.Reader) {
	sc := bufio.NewScanner(r)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line != "" && (strings.Contains(line, "ERROR") || strings.Contains(line, "FATAL")) {
			log.Printf("agy stderr: %s", line)
		}
	}
}

// ioWatchdogLoop guards against SSD write amplification (#1641) on Windows.
func (rt *AgyRuntime) ioWatchdogLoop() {
	limitMB := rt.cfg.IOWarnMBPerMin
	if limitMB <= 0 {
		limitMB = 500
	}
	limitBytesPerMin := uint64(limitMB) * 1024 * 1024
	if rt.cmd == nil || rt.cmd.Process == nil {
		return
	}
	pid := rt.cmd.Process.Pid
	prevBytes, ok := processWriteBytes(pid)
	if !ok {
		return
	}
	prevTime := time.Now()
	ticker := time.NewTicker(15 * time.Second)
	defer ticker.Stop()
	for {
		select {
		case <-rt.ioStopCh:
			return
		case now := <-ticker.C:
			if rt.closed.Load() {
				return
			}
			cur, ok := processWriteBytes(pid)
			if !ok {
				return
			}
			dt := now.Sub(prevTime).Seconds()
			if dt >= 10 && cur > prevBytes {
				delta := cur - prevBytes
				ratePerMin := uint64(float64(delta) * (60.0 / dt))
				if ratePerMin > limitBytesPerMin {
					log.Printf("agy-hermes WARNING: agy.exe high disk write rate (~%d MB/min, pid=%d); scheduling idle recycle (SSD guard)",
						ratePerMin/(1024*1024), pid)
					rt.recycleOnIdle.Store(true)
				}
			}
			prevBytes, prevTime = cur, now
		}
	}
}

func (rt *AgyRuntime) failAllPending(reason string) {
	errMsg := map[string]any{"error": map[string]any{"message": reason}}
	rt.pendingMu.Lock()
	for id, ch := range rt.pending {
		select {
		case ch <- errMsg:
		default:
		}
		delete(rt.pending, id)
	}
	for id, pChan := range rt.prompts {
		pChan.turnActive.Store(false)
		pChan.Events <- ACPEvent{Kind: "end", EndMsg: errMsg}
		delete(rt.prompts, id)
	}
	rt.pendingMu.Unlock()
}

func (rt *AgyRuntime) answerAgentRequest(msg map[string]any) {
	method, _ := msg["method"].(string)
	params, _ := msg["params"].(map[string]any)
	if method == "session/request_permission" {
		tc, _ := params["toolCall"].(map[string]any)
		name, _ := tc["name"].(string)
		opt := "deny"
		if strings.HasPrefix(name, toolPrefix) {
			opt = "allow"
		} else {
			log.Printf("agy-hermes: denied non-Hermes permission request for tool %q", name)
		}
		_ = rt.writeJSON(map[string]any{
			"jsonrpc": "2.0",
			"id":      msg["id"],
			"result":  map[string]any{"outcome": map[string]any{"outcome": "selected", "optionId": opt}},
		})
		return
	}
	_ = rt.writeJSON(map[string]any{
		"jsonrpc": "2.0",
		"id":      msg["id"],
		"error":   map[string]any{"code": -32601, "message": method + " not supported"},
	})
}

func (rt *AgyRuntime) observeUpdateMeta(params map[string]any) {
	upd, _ := params["update"].(map[string]any)
	if upd == nil {
		return
	}
	if upd["sessionUpdate"] == "usage_update" {
		if sz := int(asFloat(upd["size"])); sz > 0 {
			rt.metaMu.Lock()
			rt.observedCtxSize = sz
			rt.metaMu.Unlock()
		}
	}
}

func (rt *AgyRuntime) initialize() error {
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	res, err := rt.request(ctx, "initialize", map[string]any{
		"protocolVersion": 1,
		"clientCapabilities": map[string]any{
			"fs":       map[string]bool{"readTextFile": false, "writeTextFile": false},
			"terminal": false,
		},
		"clientInfo": map[string]any{"name": "agy-hermes", "version": appVersion},
	})
	if err != nil {
		return err
	}
	rt.metaMu.Lock()
	if info, ok := res["agentInfo"].(map[string]any); ok {
		rt.agentVersion, _ = info["version"].(string)
	}
	if caps, ok := res["agentCapabilities"].(map[string]any); ok {
		if pc, ok := caps["promptCapabilities"].(map[string]any); ok {
			rt.imageInput, _ = pc["image"].(bool)
		}
	}
	rt.metaMu.Unlock()

	authMethod := "oauth-personal"
	if rt.cfg.Auth == "api-key" {
		authMethod = "gemini-api-key"
	}
	if _, err := rt.request(ctx, "authenticate", map[string]any{"methodId": authMethod}); err != nil {
		if rt.cfg.Auth == "oauth" {
			return fmt.Errorf("%w (run `agy login` once to authenticate with Google)", err)
		}
		return err
	}
	return nil
}

func (rt *AgyRuntime) checkAgentLoaded() error {
	rt.metaMu.Lock()
	defer rt.metaMu.Unlock()
	if rt.fallbackDetected {
		return fmt.Errorf("agy fell back to default agent instead of %q", agentName)
	}
	f, err := os.Open(rt.logFile)
	if err != nil {
		return fmt.Errorf("cannot read agy log %s to confirm lean agent: %w", rt.logFile, err)
	}
	defer f.Close()
	if rt.logOffset > 0 {
		back := rt.logOffset - int64(len(fallbackMark))
		if back < 0 {
			back = 0
		}
		_, _ = f.Seek(back, io.SeekStart)
	}
	data, _ := io.ReadAll(f)
	if pos, err := f.Seek(0, io.SeekCurrent); err == nil {
		rt.logOffset = pos
	}
	if strings.Contains(string(data), fallbackMark) {
		rt.fallbackDetected = true
		return fmt.Errorf("agy did not load lean agent %q and fell back to default; refusing to serve", agentName)
	}
	return nil
}

func (rt *AgyRuntime) recordModels(res map[string]any) string {
	rt.metaMu.Lock()
	defer rt.metaMu.Unlock()

	levels := map[string][]string{}
	names := map[string]string{}
	if modelsObj, ok := res["models"].(map[string]any); ok {
		if avail, ok := modelsObj["availableModels"].([]any); ok {
			for _, item := range avail {
				m, _ := item.(map[string]any)
				mid, _ := m["modelId"].(string)
				if mid == "" {
					continue
				}
				base, lv := splitModelEffort(mid)
				if _, ok := levels[base]; !ok {
					levels[base] = []string{}
				}
				if lv != "" {
					levels[base] = append(levels[base], lv)
				}
				nm, _ := m["name"].(string)
				if nm == "" {
					nm = mid
				}
				names[base] = strings.Split(nm, " (")[0]
			}
		}
		if len(levels) > 0 {
			rt.levels = levels
			rt.modelNames = names
		}
		cur, _ := modelsObj["currentModelId"].(string)
		if cur != "" && rt.defaultModel == "" {
			rt.defaultModel, _ = splitModelEffort(cur)
		}
		return cur
	}
	return ""
}

func splitModelEffort(modelID string) (string, string) {
	for _, lv := range effortLadder {
		suffix := "-" + lv
		if strings.HasSuffix(modelID, suffix) {
			return strings.TrimSuffix(modelID, suffix), lv
		}
	}
	return modelID, ""
}

func (rt *AgyRuntime) ResolveModelID(model, effort string) (string, error) {
	rt.metaMu.RLock()
	defer rt.metaMu.RUnlock()
	if model == "" {
		model = rt.defaultModel
	}
	if model == "" {
		return "", nil
	}
	// If already a full suffixed model id whose base is known, use as-is unless effort explicitly overrides.
	base, embeddedEffort := splitModelEffort(model)
	if embeddedEffort != "" && effort == "" {
		if _, ok := rt.levels[base]; ok {
			return model, nil
		}
	}
	if _, ok := rt.levels[model]; !ok && embeddedEffort != "" {
		if _, ok := rt.levels[base]; ok {
			model = base
		}
	}
	if len(rt.levels) > 0 {
		if _, ok := rt.levels[model]; !ok {
			var known []string
			for k := range rt.levels {
				known = append(known, k)
			}
			sort.Strings(known)
			return "", fmt.Errorf("unknown agy model %q (available: %s)", model, strings.Join(known, ", "))
		}
	}
	supported := rt.levels[model]
	if len(supported) == 0 {
		return model, nil
	}
	want := strings.ToLower(strings.TrimSpace(effort))
	if alias, ok := effortAlias[want]; ok {
		want = alias
	}
	if want == "" {
		want = "medium"
	}
	for _, s := range supported {
		if s == want {
			return model + "-" + want, nil
		}
	}
	// Step down ladder if requested effort isn't supported for this model.
	idx := indexOf(effortLadder, want)
	if idx >= 0 {
		for i := idx - 1; i >= 0; i-- {
			for _, s := range supported {
				if s == effortLadder[i] {
					return model + "-" + s, nil
				}
			}
		}
	}
	return model + "-" + supported[0], nil
}

func indexOf(ss []string, target string) int {
	for i, s := range ss {
		if s == target {
			return i
		}
	}
	return -1
}

func (rt *AgyRuntime) Models() []ModelInfo {
	rt.metaMu.RLock()
	defer rt.metaMu.RUnlock()
	out := make([]ModelInfo, 0, len(rt.levels))
	for base, effs := range rt.levels {
		cp := append([]string(nil), effs...)
		sort.Slice(cp, func(i, j int) bool {
			return indexOf(effortLadder, cp[i]) < indexOf(effortLadder, cp[j])
		})
		out = append(out, ModelInfo{
			ID:      base,
			Name:    rt.modelNames[base],
			Efforts: cp,
		})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
	return out
}

func (rt *AgyRuntime) ObservedContextSize() int {
	rt.metaMu.RLock()
	defer rt.metaMu.RUnlock()
	return rt.observedCtxSize
}

func (rt *AgyRuntime) AgentVersion() string {
	rt.metaMu.RLock()
	defer rt.metaMu.RUnlock()
	return rt.agentVersion
}

func (rt *AgyRuntime) SupportsImageInput() bool {
	rt.metaMu.RLock()
	defer rt.metaMu.RUnlock()
	return rt.imageInput
}

func (rt *AgyRuntime) OpenSession(ctx context.Context) (*SessionChannel, error) {
	res, err := rt.request(ctx, "session/new", map[string]any{
		"cwd":        rt.workDir,
		"mcpServers": []any{},
		"_meta": map[string]any{
			"antigravity": map[string]any{
				"disabledTools":     residualAgyTools,
				"mcpMaxOutputBytes": mcpMaxOutputBytes,
			},
		},
	})
	if err != nil {
		return nil, err
	}
	sid, _ := res["sessionId"].(string)
	if sid == "" {
		return nil, errors.New("agy session/new returned empty sessionId")
	}
	if err := rt.checkAgentLoaded(); err != nil {
		rt.Close()
		return nil, err
	}
	ch := &SessionChannel{
		SID:     sid,
		Events:  make(chan ACPEvent, 256),
		ModelID: rt.recordModels(res),
	}
	rt.chanMu.Lock()
	rt.channels[sid] = ch
	rt.chanMu.Unlock()
	return ch, nil
}

func (rt *AgyRuntime) SelectModel(ctx context.Context, ch *SessionChannel, model, effort string) error {
	want, err := rt.ResolveModelID(model, effort)
	if err != nil {
		return err
	}
	if want == "" || ch.ModelID == want {
		return nil
	}
	if _, err := rt.request(ctx, "session/set_model", map[string]any{
		"sessionId": ch.SID,
		"modelId":   want,
	}); err != nil {
		return err
	}
	ch.ModelID = want
	return nil
}

// agy 1.6.0 silently clipped a 402178-byte prompt around 191583 bytes,
// even across multiple text blocks. This is separate from the token window.
const maxPromptBytes = 160 * 1024

func (rt *AgyRuntime) Prompt(ch *SessionChannel, blocks []map[string]any) error {
	var size int
	for _, b := range blocks {
		text, _ := b["text"].(string)
		size += len(text)
	}
	if size > maxPromptBytes {
		return fmt.Errorf("agy-hermes: ACP transport budget exceeded (%d bytes)", size)
	}
	id := rt.nextID.Add(1)
	ch.turnActive.Store(true)
	rt.pendingMu.Lock()
	rt.prompts[id] = ch
	rt.pendingMu.Unlock()
	if err := rt.writeJSON(map[string]any{
		"jsonrpc": "2.0",
		"id":      id,
		"method":  "session/prompt",
		"params": map[string]any{
			"sessionId": ch.SID,
			"prompt":    blocks,
		},
	}); err != nil {
		ch.turnActive.Store(false)
		rt.pendingMu.Lock()
		delete(rt.prompts, id)
		rt.pendingMu.Unlock()
		return err
	}
	return nil
}

func (rt *AgyRuntime) Cancel(ch *SessionChannel) {
	if ch != nil && ch.turnActive.Load() && !rt.closed.Load() {
		_ = rt.notify("session/cancel", map[string]any{"sessionId": ch.SID})
	}
}

func (rt *AgyRuntime) CloseSession(sid string) {
	rt.chanMu.Lock()
	delete(rt.channels, sid)
	rt.chanMu.Unlock()
	if rt.closed.Load() {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_, _ = rt.request(ctx, "session/close", map[string]any{"sessionId": sid})
}

func (rt *AgyRuntime) ActiveChannel(sid string) *SessionChannel {
	rt.chanMu.RLock()
	ch := rt.channels[sid]
	rt.chanMu.RUnlock()
	if ch != nil && ch.turnActive.Load() {
		return ch
	}
	return nil
}

func (rt *AgyRuntime) Close() {
	if !rt.closed.Swap(true) {
		close(rt.ioStopCh)
	}
	rt.failAllPending("agy runtime closed")
	if rt.stdin != nil {
		_ = rt.stdin.Close()
	}
	if rt.cmd != nil && rt.cmd.Process != nil {
		_ = rt.cmd.Process.Kill()
		_, _ = rt.cmd.Process.Wait()
	}
	if rt.guard != nil {
		rt.guard.Close()
	}
	if rt.wireFile != nil {
		_ = rt.wireFile.Close()
	}
	if rt.ephemeralDir != "" {
		for i := 0; i < 10; i++ {
			if err := os.RemoveAll(rt.ephemeralDir); err == nil {
				break
			}
			time.Sleep(100 * time.Millisecond)
		}
	}
}

func asFloat(v any) float64 {
	switch n := v.(type) {
	case float64:
		return n
	case int:
		return float64(n)
	case int64:
		return float64(n)
	case json.Number:
		f, _ := n.Float64()
		return f
	}
	return 0
}
