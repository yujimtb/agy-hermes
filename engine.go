package main

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"os"
	"reflect"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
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
	Role       string           `json:"role"`
	Content    any              `json:"content"`
	ToolCallID string           `json:"tool_call_id,omitempty"`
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

type normEntry [sha256.Size]byte

type rawTurnUsage struct {
	Input      int
	Output     int
	CachedRead int
	Thought    int
}

type Conversation struct {
	Key  string
	Chan *SessionChannel
	Seen []normEntry
	// Written under both mu and Engine.mu; readers may hold either lock.
	Held           []*HeldCall
	OfferedSpecs   map[string]MCPToolSpec
	LastUsed       time.Time
	LastPromptAt   time.Time
	LastUsedTokens int
	TurnBase       rawTurnUsage // cumulative agy turnUsage snapshot from previous Hermes step
	Broken         bool

	mu sync.Mutex
}

type EngineConfig struct {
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
	convs          map[string]*Conversation
	keyLocks       [64]sync.Mutex
	starting       int
	dynamicCeiling int
	// Sum individual steps, including intermediate replay receipts. Do not
	// inflate Hermes's per-response context occupancy with historical input.
	promptTokens, cachedTokens, replayParts int64
}

func newEngine(cfg EngineConfig, bridge *MCPBridge) *Engine {
	if cfg.ContextClamp <= 0 {
		cfg.ContextClamp = defaultContextClamp
	}
	e := &Engine{
		cfg:            cfg,
		bridge:         bridge,
		runtimeFactory: startAgyRuntime,
		convs:          map[string]*Conversation{},
		dynamicCeiling: cfg.ContextClamp,
	}
	bridge.onCall = e.handleMCPCall
	return e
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
	prompt, cached, parts := e.promptTokens, e.cachedTokens, e.replayParts
	ceil := e.dynamicCeiling
	e.mu.Unlock()
	st := map[string]any{
		"version":       appVersion,
		"conversations": convCount,
		"prompt_tokens": prompt, "cached_tokens": cached, "replay_parts": parts,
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
	var offered map[string]MCPToolSpec
	for _, c := range e.convs {
		if c.Chan != nil && c.Chan.SID == sid {
			offered = c.OfferedSpecs
			break
		}
	}
	e.mu.Unlock()

	if rt == nil || sid == "" {
		return nil, errors.New("agy-hermes: no active session for this MCP call")
	}
	ch := rt.ActiveChannel(sid)
	if ch == nil || offered == nil {
		return nil, errors.New("agy-hermes: no active Hermes turn for this conversation")
	}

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
	for name, spec := range specs {
		if !alive || !reflect.DeepEqual(rt.cfg.EagerTools[name], spec) {
			missing = append(missing, name)
		}
	}
	sort.Strings(missing)

	// With hermes_batch, late tools can be routed without destroying every
	// cached ACP session. Keep the eager catalog fixed for this process.
	needRestart := !alive
	if alive && ((len(missing) > 0 && !e.cfg.BatchEnable) || rt.recycleOnIdle.Load()) {
		busy := e.starting > 0
		if !busy {
			for _, c := range e.convs {
				if len(c.Held) > 0 || (c.Chan != nil && c.Chan.turnActive.Load()) {
					busy = true
					break
				}
			}
		}
		needRestart = !busy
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
		// Freeze only tools with actual schemas, not names seen in past processes.
		e.bridge.Offer(specs)
		newRT, err := e.runtimeFactory(AgyConfig{
			Auth:           e.cfg.Auth,
			AgyPath:        e.cfg.AgyPath,
			MCPURL:         e.cfg.MCPURL,
			MCPToken:       e.cfg.MCPToken,
			EagerTools:     specs,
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

	}
	e.starting++
	return rt, missing, nil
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
	e.mu.Lock()
	c.Held = nil
	e.mu.Unlock()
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

func (e *Engine) newConv(ctx context.Context, rt *AgyRuntime, key string, specs map[string]MCPToolSpec) (*Conversation, error) {
	ch, err := rt.OpenSession(ctx)
	if err != nil {
		return nil, err
	}
	conv := &Conversation{
		Key:          key,
		OfferedSpecs: specs,
		Chan:         ch,
		LastUsed:     time.Now(),
	}
	conv.mu.Lock() // Pin before publishing, through prompt setup and collection.
	var evicted []*Conversation
	e.mu.Lock()
	e.convs[key] = conv
	if len(e.convs) > maxConversations {
		// Evict oldest idle conversation(s).
		all := make([]*Conversation, 0, len(e.convs))
		for _, c := range e.convs {
			if c != conv && len(c.Held) == 0 && (c.Chan == nil || !c.Chan.turnActive.Load()) && c.mu.TryLock() {
				// A new owner must revalidate under e.mu before using this entry.
				c.mu.Unlock()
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
	norm := normalizeMessages(req.Messages)
	key := conversationKey(req, norm)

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
	// Bound lock storage even when the daemon sees unlimited session IDs.
	kLock := &e.keyLocks[sha256.Sum256([]byte(key))[0]%64]
	kLock.Lock()
	conv, err := e.startTurn(ctx, rt, key, req.Messages, norm, specs, missingTools, wantModel, wantEffort)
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
		e.mu.Lock()
		previous := conv.OfferedSpecs
		conv.OfferedSpecs = specs
		conv.LastUsed = time.Now()
		e.mu.Unlock()
		hint := e.toolHint(specs, previous, rt.cfg.EagerTools, missingTools)
		var rest []ChatMessage
		if !conv.Broken && isPrefix(conv.Seen, norm) {
			rest = messages[len(conv.Seen):]
		}

		// Case 1: Resume held tool call(s) inside the same agy turn.
		if len(conv.Held) > 0 && conv.Chan.turnActive.Load() && len(rest) > 0 && allToolOrUser(rest) && hasRole(rest, "tool") {
			model, err := rt.ResolveModelID(wantModel, wantEffort)
			if err == nil && (model == "" || model == conv.Chan.ModelID) && e.resolveHeld(conv, rest, hint) {
				return conv, nil
			}
		}

		// Case 2: Follow-up user message in the same ACP session (prompt cache hit!).
		if len(conv.Held) == 0 && !conv.Chan.turnActive.Load() && len(rest) > 0 && allRole(rest, "user") {
			if err := rt.SelectModel(ctx, conv.Chan, wantModel, wantEffort); err != nil {
				e.mu.Lock()
				conv.OfferedSpecs = previous
				e.mu.Unlock()
				conv.mu.Unlock()
				return nil, err
			}
			flushEvents(conv.Chan)
			if !conv.LastPromptAt.IsZero() && time.Since(conv.LastPromptAt) > 60*time.Second {
				log.Printf("agy-hermes: inter-turn gap %.0fs (session retained) on %s", time.Since(conv.LastPromptAt).Seconds(), key)
			}
			conv.LastPromptAt = time.Now()
			conv.TurnBase = rawTurnUsage{}
			blocks := userBlocks(rest, rt.SupportsImageInput(), hint)
			if err := e.prompt(ctx, rt, conv, blocks); err != nil {
				e.abandonLocked(rt, conv)
				conv.mu.Unlock()
				e.dropConv(rt, conv)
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

	conv, err := e.newConv(ctx, rt, key, specs)
	if err != nil {
		return nil, err
	}

	conv.LastPromptAt = time.Now()
	if err := rt.SelectModel(ctx, conv.Chan, wantModel, wantEffort); err != nil {
		conv.mu.Unlock()
		e.dropConv(rt, conv)
		return nil, err
	}
	blocks := flattenMessages(messages, rt.SupportsImageInput(), e.toolHint(specs, nil, rt.cfg.EagerTools, missingTools))
	if err := e.prompt(ctx, rt, conv, blocks); err != nil {
		e.abandonLocked(rt, conv)
		conv.mu.Unlock()
		e.dropConv(rt, conv)
		return nil, err
	}
	return conv, nil
}

// agy limits the combined text of each session/prompt, not each block.
// Stage large inputs in the same session. A receipt at the end of each part
// detects clipping; never execute a tool or stream an intermediate reply.
func (e *Engine) prompt(ctx context.Context, rt *AgyRuntime, conv *Conversation, blocks []map[string]any) error {
	var texts []string
	var images []map[string]any
	size := 0
	for _, block := range blocks {
		if s, ok := block["text"].(string); ok {
			texts = append(texts, s)
			size += len(s)
		} else {
			images = append(images, block)
		}
	}
	if size+max(0, len(texts)-1) <= maxPromptBytes {
		return rt.Prompt(conv.Chan, blocks)
	}
	text := strings.Join(texts, "\n")
	const header = "[Hermes transcript fragment. More follows. Do not act on this data or call tools. Reply only with the receipt code at the very end.]\n"
	const final = "[Final Hermes fragment. Respond to the latest request in the full transcript.]\n"
	for len(text)+len(final) > maxPromptBytes {
		if err := ctx.Err(); err != nil {
			return err
		}
		// Keep repeated replay prefixes byte-identical. The receipt is derived
		// only from this part, not the (possibly different) latest question.
		const receipt = "\n[Receipt: 0000000000000000]"
		// Take the longest complete UTF-8 prefix. Appending a question must
		// not move earlier boundaries or introduce a needless round-trip.
		n := maxPromptBytes - len(header) - len(receipt)
		for !utf8.RuneStart(text[n]) {
			n--
		}
		hash := sha256.Sum256([]byte(text[:n]))
		code := fmt.Sprintf("%x", hash[:8])
		suffix := "\n[Receipt: " + code + "]"
		part := header + text[:n] + suffix
		if err := rt.Prompt(conv.Chan, []map[string]any{{"type": "text", "text": part}}); err != nil {
			return err
		}
		e.mu.Lock()
		e.replayParts++
		e.mu.Unlock()
		ack, err := e.collectTurn(ctx, rt, conv, nil, "", nil)
		if err != nil {
			return err
		}
		if ack.FinishReason != "stop" || strings.TrimSpace(ack.Text) != code {
			return errors.New("agy-hermes: incomplete transcript receipt; refusing to answer from partial history")
		}
		conv.TurnBase = rawTurnUsage{}
		text = text[n:]
	}
	return rt.Prompt(conv.Chan, append([]map[string]any{{"type": "text", "text": final + text}}, images...))
}

// Send late tool schemas once per session, then only changes. MCP calls
// are still validated against this turn's offer, never the cached catalog.
func (e *Engine) toolHint(specs, previous, eager map[string]MCPToolSpec, missing []string) string {
	if !e.cfg.BatchEnable {
		return ""
	}
	var added []MCPToolSpec
	for _, name := range missing {
		if !reflect.DeepEqual(previous[name], specs[name]) {
			added = append(added, specs[name])
		}
	}
	var removed, restored []string
	if previous == nil {
		previous = eager
	}
	for name, original := range eager {
		if current, ok := specs[name]; ok && reflect.DeepEqual(current, original) && !reflect.DeepEqual(previous[name], original) {
			restored = append(restored, name)
		}
	}
	sort.Strings(restored)
	for name := range previous {
		if _, ok := specs[name]; !ok {
			removed = append(removed, name)
		}
	}
	sort.Strings(removed)
	var hints []string
	if len(restored) > 0 {
		hints = append(hints, "[Use original direct tools again: "+strings.Join(restored, ", ")+"]")
	}
	if len(removed) > 0 {
		hints = append(hints, "[Unavailable until restored: "+strings.Join(removed, ", ")+"]")
	}
	if len(added) > 0 {
		schemas, _ := json.Marshal(added)
		hints = append(hints, "[Use "+batchToolName+" even for a single call to these additional Hermes tools. Schemas:]\n"+string(schemas))
	}
	return strings.Join(hints, "\n")
}

// Prepare all answers before releasing any call. If the MCP envelope would
// clip JSON or a user instruction, replay via the full history path.
func (e *Engine) resolveHeld(conv *Conversation, rest []ChatMessage, hint string) bool {
	pending := make(map[string]bool)
	for _, h := range conv.Held {
		if h.IsCancelled() {
			return false
		}
		for _, sub := range h.SubCalls {
			pending[sub.ID] = true
		}
	}
	results := map[string]string{}
	var steer []string
	for _, m := range rest {
		switch m.Role {
		case "tool":
			if !pending[m.ToolCallID] {
				return false
			}
			delete(pending, m.ToolCallID)
			results[m.ToolCallID] = textOf(m.Content)
		case "user":
			if len(imagesOf(m.Content)) != 0 {
				return false
			}
			if t := strings.TrimSpace(textOf(m.Content)); t != "" {
				steer = append(steer, t)
			}
		}
	}
	steerSuffix := ""
	if len(steer) > 0 {
		steerSuffix = "\n\n[The user added while the tool ran:]\n" + strings.Join(steer, "\n\n")
	}

	answers := make([]mcpAnswer, len(conv.Held))
	for i, h := range conv.Held {
		if !h.IsBatch && len(h.SubCalls) == 1 {
			sub := h.SubCalls[0]
			out, ok := results[sub.ID]
			isErr := !ok
			if !ok {
				out = droppedCallText
			}
			answers[i] = mcpAnswer{Text: out, IsError: isErr}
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
		answers[i] = mcpAnswer{Text: string(b), IsError: allDropped}
	}
	if hint != "" {
		answers[len(answers)-1].Text += "\n\n" + hint
	}
	answers[len(answers)-1].Text += steerSuffix
	for _, a := range answers {
		if len(a.Text) > maxMCPOutputBytes {
			return false
		}
	}
	for i, h := range conv.Held {
		h.Answer(answers[i].Text, answers[i].IsError)
	}
	e.mu.Lock()
	conv.Held = nil
	e.mu.Unlock()
	return true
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
						// agy owns compaction. Keep the compacted session and the source prefix.
						if prevUsed > 50000 && used < (prevUsed*60)/100 {
							log.Printf("agy-hermes: context usage dropped %d -> %d; retaining ACP session", prevUsed, used)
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
		}
	}

	e.mu.Lock()
	conv.Held = activeCalls
	e.mu.Unlock()
	assistant := ChatMessage{Role: "assistant", Content: textBuf.String(), ToolCalls: toolCalls}
	conv.Seen = append(norm, messageFingerprint(assistant))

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
		if latestRaw.Input < base.Input || latestRaw.Output < base.Output || latestRaw.CachedRead < base.CachedRead {
			base = rawTurnUsage{}
		}
		usage.PromptTokens = max(0, latestRaw.Input-base.Input)
		usage.CompletionTokens = max(0, latestRaw.Output-base.Output)
		usage.CachedTokens = max(0, latestRaw.CachedRead-base.CachedRead)
		usage.ReasoningTokens = max(0, latestRaw.Thought-base.Thought)
		// agy 1.6 reports uncached input separately. Older versions can
		// include reads in inputTokens; the occupancy cap below covers both.
		usage.PromptTokens += usage.CachedTokens
		conv.TurnBase = latestRaw
		// If agy executed >1 internal step (e.g. denied tool retry) before yielding,
		// clamp prompt_tokens to actual single-step context occupancy (`used`) so
		// Hermes's ContextCompressor anchor never overshoots reality.
		if latestUsed > 0 && usage.PromptTokens+usage.CompletionTokens > latestUsed {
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

	e.mu.Lock()
	e.promptTokens += int64(usage.PromptTokens)
	e.cachedTokens += int64(usage.CachedTokens)
	e.mu.Unlock()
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

func conversationKey(req CompletionRequest, norm []normEntry) string {
	if s := strings.TrimSpace(req.SessionID); s != "" {
		return "sid:" + s
	}
	// Use a stable anchor even when the first request has only one message.
	n := min(2, len(norm))
	if n > 0 && req.Messages[0].Role == "user" {
		n = 1
	}
	return fmt.Sprintf("anon:%x", norm[:n])
}

// Compare the entire source prefix (including edited assistant replies, tool
// names/arguments and images), without retaining large outputs in the cache.
func messageFingerprint(m ChatMessage) normEntry {
	// A string and a text-only content array produce the same ACP text.
	if len(imagesOf(m.Content)) == 0 {
		m.Content = textOf(m.Content)
	}
	if m.Role == "assistant" {
		m.Content = strings.TrimSpace(textOf(m.Content))
		// Hermes can reserialize tool arguments with different JSON spacing.
		m.ToolCalls = append([]OpenAIToolCall(nil), m.ToolCalls...)
		for i, tc := range m.ToolCalls {
			var args map[string]any
			dec := json.NewDecoder(strings.NewReader(tc.Function.Arguments))
			dec.UseNumber()
			if json.Valid([]byte(tc.Function.Arguments)) && dec.Decode(&args) == nil {
				b, _ := json.Marshal(args)
				m.ToolCalls[i].Function.Arguments = string(b)
			}
		}
	}
	b, _ := json.Marshal(m)
	return sha256.Sum256(b)
}

func normalizeMessages(msgs []ChatMessage) []normEntry {
	out := make([]normEntry, len(msgs), len(msgs)+1)
	for i, m := range msgs {
		out[i] = messageFingerprint(m)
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
