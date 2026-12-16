package main

import (
	"encoding/json"
	"fmt"
	"io"
	"log"
	"os"
	"strings"
	"time"
)

const appVersion = "0.1.0"

func main() {
	log.SetFlags(log.LstdFlags | log.Lmicroseconds)
	if len(os.Args) < 2 {
		printUsage()
		os.Exit(2)
	}
	switch os.Args[1] {
	case "serve":
		if err := runServe(); err != nil {
			log.Fatalf("agy-hermes serve: %v", err)
		}
	case "hook":
		runHook(os.Args[2:])
	case "doctor":
		if err := runDoctor(); err != nil {
			fmt.Fprintf(os.Stderr, "doctor failed: %v\n", err)
			os.Exit(1)
		}
	case "stop":
		if err := runStop(); err != nil {
			fmt.Fprintf(os.Stderr, "stop: %v\n", err)
			os.Exit(1)
		}
	case "version", "-v", "--version":
		fmt.Println(appVersion)
	default:
		printUsage()
		os.Exit(2)
	}
}

func printUsage() {
	fmt.Fprintln(os.Stderr, "Usage: agy-hermes <serve|hook|doctor|stop|version>")
}

// runHook implements agy's PreToolUse hook (~2ms startup, zero deps).
// Allows only tools starting with prefix (e.g. "mcp_h_"); denies everything else fail-closed.
func runHook(args []string) {
	prefix := toolPrefix
	denyLog := ""
	if len(args) >= 1 && args[0] != "" {
		prefix = args[0]
	}
	if len(args) >= 2 {
		denyLog = args[1]
	}
	raw, err := io.ReadAll(os.Stdin)
	if err != nil {
		writeHookResp("deny", "agy-hermes hook: failed to read stdin")
		return
	}
	var payload struct {
		ToolCall struct {
			Name string `json:"name"`
		} `json:"toolCall"`
	}
	if err := json.Unmarshal(raw, &payload); err != nil {
		writeHookResp("deny", "agy-hermes hook: malformed JSON")
		return
	}
	name := strings.TrimSpace(payload.ToolCall.Name)
	if strings.HasPrefix(name, prefix) {
		writeHookResp("allow", "")
		return
	}
	if denyLog != "" {
		if f, err := os.OpenFile(denyLog, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600); err == nil {
			rec, _ := json.Marshal(map[string]string{
				"t":    time.Now().Format(time.RFC3339),
				"tool": name,
			})
			_, _ = f.Write(append(rec, '\n'))
			_ = f.Close()
		}
	}
	if name == "" {
		name = "?"
	}
	writeHookResp("deny", fmt.Sprintf("agy-hermes: %s is disabled; use only the provided Hermes tools", name))
}

func writeHookResp(decision, reason string) {
	resp := map[string]string{"decision": decision}
	if reason != "" {
		resp["reason"] = reason
	}
	_ = json.NewEncoder(os.Stdout).Encode(resp)
}
