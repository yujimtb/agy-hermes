"""Thin Hermes model-provider plugin backed by the single `agy-hermes` Go daemon.

All ACP process management, ephemeral --gemini-dir isolation, Parked-MCP HTTP
server, hermes_batch unpacking/packing, context-window clamping, and SSD write
watchdog live in the `agy-hermes` binary. This file only ensures the daemon is
running and points Hermes's native OpenAI SDK client at it.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

FALLBACK_MODELS = (
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-4-hydrogen",
    "claude-sonnet-5-5",
    "claude-opus-5-5",
)
EFFORTS = ("low", "medium", "high", "xhigh")
_START_LOCK = threading.Lock()


def _state_dir() -> Path:
    override = os.environ.get("AGY_HERMES_STATE_DIR", "").strip()
    return Path(override) if override else (Path.home() / ".agy-hermes")


def _daemon_bin() -> str:
    env_bin = os.environ.get("AGY_HERMES_BIN", "").strip()
    if env_bin:
        return env_bin
    exe = "agy-hermes.exe" if os.name == "nt" else "agy-hermes"
    here = Path(__file__).resolve().parent
    for cand in (here / exe, _state_dir() / "bin" / exe, here.parent.parent / exe):
        if cand.is_file():
            return str(cand)
    found = shutil.which("agy-hermes")
    if found:
        return found
    raise FileNotFoundError(
        f"agy-hermes binary not found (checked {here / exe}, {_state_dir() / 'bin' / exe}, PATH, AGY_HERMES_BIN)"
    )


def _read_live_daemon() -> dict[str, Any] | None:
    path = _state_dir() / "daemon.json"
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
        port = int(info["port"])
        token = str(info["token"])
    except Exception:
        return None
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=1.5) as resp:
            if resp.status == 200:
                return {"port": port, "token": token}
    except Exception:
        return None
    return None


def _ensure_daemon() -> dict[str, Any]:
    live = _read_live_daemon()
    if live:
        return live
    with _START_LOCK:
        live = _read_live_daemon()
        if live:
            return live
        bin_path = _daemon_bin()
        state = _state_dir()
        state.mkdir(parents=True, exist_ok=True)
        log_path = state / "daemon.log"
        log_file = open(log_path, "ab")
        try:
            kwargs: dict[str, Any] = {
                "stdin": subprocess.DEVNULL,
                "stdout": log_file,
                "stderr": log_file,
            }
            if os.name == "nt":
                # Detached background daemon without console window.
                kwargs["creationflags"] = (
                    subprocess.DETACHED_PROCESS
                    | subprocess.CREATE_NEW_PROCESS_GROUP
                    | subprocess.CREATE_NO_WINDOW
                )
            else:
                kwargs["start_new_session"] = True
            subprocess.Popen([bin_path, "serve"], **kwargs)
        finally:
            log_file.close()

        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            live = _read_live_daemon()
            if live:
                return live
            time.sleep(0.15)
        raise RuntimeError(f"agy-hermes daemon failed to start within 15s (see {log_path})")


def _daemon_get_json(path: str, timeout: float = 20.0) -> Any:
    info = _ensure_daemon()
    req = urllib.request.Request(
        f"http://127.0.0.1:{info['port']}{path}",
        headers={"Authorization": f"Bearer {info['token']}"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


class AgyHermesProfile(ProviderProfile):
    def create_client(self, **client_kwargs: Any) -> Any:
        from openai import OpenAI

        info = _ensure_daemon()
        timeout = client_kwargs.get("timeout") or 900.0
        return OpenAI(
            base_url=f"http://127.0.0.1:{info['port']}/v1",
            api_key=info["token"],
            max_retries=0,
            timeout=timeout,
        )

    def discover_models(self, **kwargs: Any) -> list[dict[str, Any]] | None:
        try:
            payload = _daemon_get_json("/v1/models", timeout=20.0)
            data = payload.get("data") if isinstance(payload, dict) else None
            if isinstance(data, list) and data:
                return [
                    {
                        "id": m["id"],
                        "name": m.get("name") or m["id"],
                        "context_length": m.get("context_length"),
                    }
                    for m in data
                    if isinstance(m, dict) and m.get("id")
                ]
        except Exception:
            pass
        return None

    def fetch_models(
        self, *, api_key: str | None = None, base_url: str | None = None, timeout: float = 30.0
    ) -> list[str] | None:
        found = self.discover_models()
        return [m["id"] for m in found] if found else None

    def fetch_account_usage(self, *, base_url: str | None = None, api_key: str | None = None):
        if os.environ.get("HERMES_AGY_AUTH", "oauth") != "oauth":
            return None
        try:
            raw = _daemon_get_json("/v1/usage", timeout=20.0)
        except Exception:
            return None
        data = (raw.get("command") or {}).get("data") if isinstance(raw, dict) else None
        groups = (data or {}).get("groups") if isinstance(data, dict) else None
        if not isinstance(groups, list) or not groups:
            return None
        from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow

        windows = []
        for g in groups:
            gname = str(g.get("name") or "quota")
            for b in g.get("buckets") or []:
                frac = b.get("remaining_fraction")
                if not isinstance(frac, (int, float)):
                    continue
                left_pct = max(0.0, min(100.0, float(frac) * 100.0))
                wlabel = str(b.get("window") or b.get("name") or "window")
                reset_raw = b.get("reset_time")
                reset_dt = None
                if isinstance(reset_raw, str) and reset_raw:
                    try:
                        reset_dt = datetime.fromisoformat(reset_raw.replace("Z", "+00:00"))
                    except ValueError:
                        pass
                windows.append(
                    AccountUsageWindow(
                        label=f"{gname} ({wlabel})",
                        used_percent=max(0.0, min(100.0, 100.0 - left_pct)),
                        reset_at=reset_dt,
                        detail=f"{left_pct:.0f}% left",
                        scope="model",
                    )
                )
        if not windows:
            return None
        return AccountUsageSnapshot(
            provider=self.name,
            source="agy_usage",
            fetched_at=datetime.now(timezone.utc),
            windows=tuple(windows),
            raw=raw,
        )

    def supported_reasoning_efforts(self, model: str | None) -> tuple[str, ...] | None:
        return EFFORTS

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, **context: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        extra: dict[str, Any] = {}
        session_id = context.get("session_id")
        if isinstance(session_id, str) and session_id:
            extra["_agy_session_id"] = session_id
        if isinstance(reasoning_config, dict):
            if reasoning_config.get("enabled") is False:
                extra["_agy_effort"] = "low"
            elif reasoning_config.get("effort"):
                extra["_agy_effort"] = str(reasoning_config["effort"])
        return extra, {}


profile = AgyHermesProfile(
    name="agy-hermes",
    aliases=("agy-acp",),
    display_name="Google Antigravity (agy-hermes Go daemon)",
    description="Gemini via agy acp with Hermes tools over HTTP Parked-MCP, batching, and live context clamping",
    signup_url="https://antigravity.google/cli",
    base_url="agy-hermes://local",
    api_mode="chat_completions",
    auth_type="external_process",
    process_command="agy",
    process_args=("acp",),
    process_command_env_vars=("HERMES_AGY_COMMAND", "AGY_CLI_PATH"),
    default_aux_model="",
    fallback_models=FALLBACK_MODELS,
    supports_vision=True,
    supports_streaming=True,
)

register_provider(profile)
