"""Antigravity coding agent: Google's signed ``agy acp`` (official Agent Client Protocol
JSON-RPC over stdio) on the person's Google sign-in (their Google AI plan), with Ducky's
``uefn`` tools in agy's MCP config.

Using ``agy acp`` instead of ``agy -p --output-format stream-json`` streams real
``agent_thought_chunk`` summaries, full tool arguments/outputs, live context usage, model
and thinking-level selection, and clean ``session/resume`` without history replay.

agy reads one MCP config for the whole PC (``~/.gemini/config/mcp_config.json``), so the
``uefn`` server written there carries no chat identity: each chat's ``DUCKY_*`` identity
rides the agy process environment, which the bridge it starts inherits. Two chats at
once never rewrite each other's file.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

try:
    from backend.plugin_api import CodingAgentCapabilities, CodingAgentInfo, CodingAgentLaunchResult
except ImportError:  # app older than backend.plugin_api
    from backend.agent.coding_agents.base import CodingAgentCapabilities, CodingAgentInfo, CodingAgentLaunchResult
try:
    from backend.plugin_api import truncate_tool_result
except ImportError:  # app older than backend.plugin_api
    from backend.agent.coding_agents.cli_shared import truncate_tool_result
try:
    from backend.plugin_api import coding_agent_cfg
except ImportError:  # app older than backend.plugin_api
    from backend.agent.coding_agents.settings_helpers import coding_agent_cfg

from . import agy_cli
from .agy_acp import (
    ACP_PROTOCOL_VERSION,
    AcpCancelled,
    AcpError,
    AcpMethodNotFound,
    AcpProtocolError,
    AcpRemoteError,
    AcpTimeout,
    JsonRpcStdioClient,
    build_acp_argv,
)
from .native_tools import normalize_native_tool, seed_before_edit

AGENT_ID = "antigravity"
LABEL = "Antigravity"
_EFFORT_ENV = "DUCKY_AGY_EFFORT"
_VALID_EFFORTS = frozenset({"low", "medium", "high", "xhigh", "max"})
_EFFORT_SUFFIXES = ("-low", "-medium", "-high", "-xhigh", "-max")
_HANDSHAKE_TIMEOUT_S = 60.0
AUTO_ROW = {"id": "auto", "name": "Auto (Antigravity picks)", "provider": LABEL}
NEEDS_LOGIN = "Sign in to Antigravity with Google: Settings → LLMs → Google → Antigravity → Log in."
LIMITED = ("Your Google AI plan hit its Antigravity limit (429 / quota). Wait and send again, or pick "
           "another model.")
STALE_SESSION_MARKERS = ("conversation not found", "unknown conversation", "invalid conversation",
                         "no conversation", "could not find conversation",
                         "session not found", "unknown session", "no such session")
_LIMIT_RE = re.compile(r"quota exceeded|resource[_ ]exhausted|\b429\b|too many requests|rate limit"
                       r"|exhausted your (?:daily |weekly )?(?:quota|capacity|limit)", re.I)
ARG_PROMPT_MAX = 6000  # the rest of a message goes in a file: Windows caps a command line at ~32K
_RUN_ID_FLAG = "--ducky-run-id"
# A long agy conversation can go silent mid-turn: no output, no exit, no error (Nov 23 2026).
# ponytail: fixed limits; a tool running counts as alive for longer (a Verse build takes minutes).
IDLE_S = 240.0
TOOL_IDLE_S = 900.0
STALLED = ("Antigravity stopped responding twice (no output for minutes). Send your message "
           "again, or pick another model.")


def recover_note(conv_id: str) -> str:
    return ("(Ducky: this chat's earlier Antigravity conversation stopped responding and was "
            f"replaced by this new one. First catch up with ducky_read_chat(conv_id=\"{conv_id}\"), "
            "check what was already changed, then do the message below.)\n\n")


HEARTBEAT_S = 45.0


def watch_stall(state: "AgyStream", stop: threading.Event, user_cancel: threading.Event | None, *,
                idle_s: float = IDLE_S, tool_idle_s: float = TOOL_IDLE_S, poll: float = 2.0,
                heartbeat_s: float = HEARTBEAT_S) -> threading.Event:
    """Sets ``stop`` (which kills agy) on the person's Stop, or when agy prints nothing for
    too long; emits a periodic wait heartbeat so long silent steps never look frozen."""
    stalled = threading.Event()

    def loop() -> None:
        next_beat = heartbeat_s if heartbeat_s > 0 else float("inf")
        last_seen_ref = state.last_seen
        while not stop.wait(poll):
            if user_cancel is not None and user_cancel.is_set():
                stop.set()
                return
            if state.last_seen != last_seen_ref:
                last_seen_ref = state.last_seen
                next_beat = heartbeat_s if heartbeat_s > 0 else float("inf")
            elapsed = time.monotonic() - state.last_seen
            limit = tool_idle_s if state._open else idle_s
            if elapsed > limit:
                stalled.set()
                stop.set()
                return
            if elapsed >= next_beat and limit >= heartbeat_s:
                active_tool = next(iter(state._open.values()), "")
                if active_tool:
                    msg = f"Waiting on {active_tool} ({int(elapsed)}s)…"
                elif state._last_status:  # the phase update_focus / update_steps last named
                    msg = f"{state._last_status} ({int(elapsed)}s)…"
                else:
                    msg = f"Waiting on Antigravity ({int(elapsed)}s)…"
                try:
                    state._emit({"type": "status", "text": msg})
                except Exception:
                    pass
                next_beat = elapsed + heartbeat_s

    threading.Thread(target=loop, daemon=True, name=f"agy-watch-{state.conv_id[:8]}").start()
    return stalled


def is_limit_error(text: str) -> bool:
    return isinstance(text, str) and bool(_LIMIT_RE.search(text))


def mcp_config_file() -> Path:
    return Path.home() / ".gemini" / "config" / "mcp_config.json"


def _strip_run_id(args: list[Any]) -> list[Any]:
    out: list[Any] = []
    skip = False
    for a in args:
        if skip:
            skip = False
            continue
        if a == _RUN_ID_FLAG:
            skip = True
            continue
        if isinstance(a, str) and a.startswith(_RUN_ID_FLAG + "="):
            continue
        out.append(a)
    return out


def shared_server(server: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """(the block for agy's PC-wide config, the env this chat's agy process carries)."""
    env = {str(k): str(v) for k, v in (server.get("env") or {}).items()}
    proc_env = dict(env)
    block: dict[str, Any] = {k: v for k, v in server.items() if k not in ("env", "args")}
    block["args"] = _strip_run_id(list(server.get("args") or []))
    keep = {k: v for k, v in env.items() if not k.startswith("DUCKY_")}
    bridge = env.get("DUCKY_BRIDGE_ARGV")
    if bridge:
        try:
            keep["DUCKY_BRIDGE_ARGV"] = json.dumps(_strip_run_id(json.loads(bridge)))
        except (ValueError, TypeError):
            pass
    # ponytail: assumes agy hands its own env to the servers it starts (every MCP client
    # here does); identity in the file instead would race between chats.
    if keep:
        block["env"] = keep
    block["disabled"] = False
    return block, proc_env


_MCP_LOCK = threading.Lock()


def _atomic_write_json(target: Path, payload: dict[str, Any]) -> None:
    """Write ``target`` atomically with Windows retry on brief sharing conflicts."""
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2)
    tmp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=target.name + ".",
            suffix=".ducky.tmp",
            delete=False,
        ) as stream:
            tmp = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(5):
            try:
                os.replace(tmp, target)
                tmp = None
                break
            except PermissionError as exc:
                if getattr(exc, "winerror", None) not in (5, 32, 33) or attempt == 4:
                    raise
                time.sleep(0.01 * (2**attempt))
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def merge_mcp(host_config_path: str, target: Path | None = None) -> dict[str, str]:
    """Put Ducky's ``uefn`` server in agy's config (the person's other servers stay); returns
    the env this chat's agy process needs. The file is only rewritten when it changes."""
    try:
        servers = json.loads(Path(host_config_path).read_text(encoding="utf-8")).get("mcpServers") or {}
    except (OSError, ValueError, AttributeError):
        return {}
    server = servers.get("uefn") or next(iter(servers.values()), None)
    if not isinstance(server, dict):
        return {}
    block, proc_env = shared_server(server)
    target = target or mcp_config_file()
    with _MCP_LOCK:
        try:
            current = json.loads(target.read_text(encoding="utf-8"))
            if not isinstance(current, dict):
                current = {}
        except (OSError, ValueError):
            current = {}
        mine = current.setdefault("mcpServers", {})
        if not isinstance(mine, dict):
            current["mcpServers"] = mine = {}
        if mine.get("uefn") != block:
            mine["uefn"] = block
            _atomic_write_json(target, current)
    return proc_env


def prompt_dir(conv_id: str) -> Path:
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".cache") / "UEFN-Ducky" / "antigravity"
    folder = base / re.sub(r"[^\w.-]", "_", conv_id or "chat")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def build_prompt(folder: Path, system_prompt: str, prompt: str, *, resumed: bool) -> str:
    """The ``-p`` text. The system prompt (new conversations only) and a long message go in
    files in ``folder``, which agy is given with ``--add-dir``."""
    lines: list[str] = []
    system = (system_prompt or "").strip()
    if system and not resumed:
        path = folder / "instructions.md"
        path.write_text(system, encoding="utf-8")
        lines.append(f"First read {path} and follow it for this whole conversation.")
    if len(prompt) > ARG_PROMPT_MAX or "\x00" in prompt:
        path = folder / "message.md"
        path.write_text(prompt, encoding="utf-8")
        lines.append(f"The person's message is in {path}. Do what it asks.")
    else:
        lines.append(prompt)
    return "\n\n".join(lines)


def _image_prompt_suffix(image_paths: list[str] | None, conv_id: str) -> tuple[str, list[str]]:
    """Build Ducky ``view_image`` prompt suffix + extra readable dirs for attached images/captures."""
    extra_dirs: list[str] = []
    parts: list[str] = []
    images = [str(p) for p in (image_paths or []) if str(p).strip()]
    if images:
        for p in images:
            parent = str(Path(p).resolve().parent)
            if parent not in extra_dirs:
                extra_dirs.append(parent)
        listed = "\n".join(f"- {p}" for p in images)
        parts.append(
            "The user attached image file(s) with this message. Look at each with Ducky's "
            f"`view_image` tool (pass the absolute path):\n{listed}"
        )
    try:
        try:
            from backend.plugin_api import chat_attachments_dir
        except ImportError:
            from frontend.ui_web.conversation_attachments import chat_attachments_dir

        captures = chat_attachments_dir(conv_id, create=True)
        if captures is not None:
            cap_str = str(captures)
            if cap_str not in extra_dirs:
                extra_dirs.append(cap_str)
    except Exception:
        pass
    suffix = ("\n\n" + "\n\n".join(parts)) if parts else ""
    return suffix, extra_dirs


def _model_has_effort_suffix(model: str) -> bool:
    mid = (model or "").strip().lower()
    return any(mid.endswith(s) for s in _EFFORT_SUFFIXES)


def _normalize_effort(effort: str) -> str:
    val = (effort or "").strip().lower()
    return val if val in _VALID_EFFORTS else ""


def build_argv(*, binary: str, prompt: str, model: str, extra_args: str, auto_approve: bool,
               add_dir: str = "", extra_dirs: list[str] | None = None, session_id: str = "") -> list[str]:
    argv = [binary, "-p", prompt, "--output-format", "stream-json"]
    mid = (model or "").strip()
    if mid and mid.lower() not in ("auto", "default"):
        argv += ["--model", mid]
    if (session_id or "").strip():
        argv += ["--conversation", session_id.strip()]
    if auto_approve:
        argv.append("--dangerously-skip-permissions")
    seen_dirs: set[str] = set()
    for d in ([add_dir] if add_dir else []) + list(extra_dirs or []):
        ds = str(d or "").strip()
        if ds and ds not in seen_dirs:
            seen_dirs.add(ds)
            argv += ["--add-dir", ds]
    if (extra_args or "").strip():
        argv += shlex.split(extra_args, posix=False)
    return argv


def _inferred_context_limit(model: str) -> int:
    """Fallback context window when agy's usage payload omits ``context_window``."""
    mid = (model or "").strip().lower()
    if not mid or mid in ("auto", "default"):
        return 0
    if mid.startswith("gemini-"):
        return 1_000_000
    if mid.startswith("claude-"):
        return 200_000
    if mid.startswith(("gpt-5", "gpt-6")):
        return 272_000
    return 0


def _num(d: dict[str, Any], *keys: str) -> int:
    for k in keys:
        try:
            v = int(d.get(k) or 0)
        except (TypeError, ValueError):
            continue
        if v:
            return max(0, v)
    return 0


_IGNORED_STEP_TYPES = frozenset({
    "user_input",
    "system_message",
    "system",
    "ephemeral_message",
    "conversation_history",
    "checkpoint",
    "context_checkpoint",
    "metadata",
    "init",
    "result",
    "noop",
})
_THOUGHT_STEP_TYPES = frozenset({
    "agent_thought",
    "thought",
    "thinking",
    "reasoning",
    "planner_thought",
})
_RESPONSE_STEP_TYPES = frozenset({
    "agent_response",
    "planner_response",
    "assistant_response",
    "model_response",
    "text",
})
_TOOL_STEP_TYPES = frozenset({
    "tool",
    "tool_call",
    "tool_use",
    "mcp_tool",
    "mcp_tool_call",
    "command",
    "command_execution",
    "file_read",
    "file_write",
    "file_edit",
    "code_action",
    "web_search",
    "browser_action",
})
_DONE_STATES = frozenset({"DONE", "COMPLETED", "COMPLETE", "SUCCESS", "ERROR", "FAILED", "CANCELED", "CANCELLED"})
_FAIL_STATES = frozenset({"ERROR", "FAILED", "CANCELED", "CANCELLED"})


def _normalize_tool_name(raw: str) -> str:
    name = (raw or "").strip()
    for prefix in ("mcp__uefn__", "mcp_uefn_", "default_api:", "uefn:"):  # mcp_uefn_ = agy acp
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name or "tool"


def _parse_tool_args(step: dict[str, Any], info: dict[str, Any]) -> dict[str, Any]:
    raw: Any = None
    for container in (info, step):
        for key in ("parameters", "arguments", "args", "input"):
            val = container.get(key)
            if val is not None and val != "" and val != {}:
                raw = val
                break
        if raw is not None:
            break
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        text = raw.strip()
        if text.startswith("{"):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    return parsed
            except ValueError:
                pass
        return {"raw": text} if text else {}
    return {"raw": raw} if raw is not None else {}


def _flatten_tool_output(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        if parts:
            return "\n".join(parts)
        try:
            return json.dumps(value, ensure_ascii=False)
        except (TypeError, ValueError):
            return str(value)
    if isinstance(value, dict):
        content = value.get("content")
        if isinstance(content, (list, str)):
            flat = _flatten_tool_output(content)
            if flat:
                return flat
        for key in ("text", "output", "result", "message", "error"):
            v = value.get(key)
            if isinstance(v, str) and v.strip():
                return v
        try:
            return json.dumps(value, ensure_ascii=False)
        except (TypeError, ValueError):
            return str(value)
    return str(value)


def _extract_tool_result(step: dict[str, Any], info: dict[str, Any]) -> str:
    for container in (info, step):
        for key in ("output", "result", "response", "error"):
            val = container.get(key)
            if val is not None and val != "":
                text = _flatten_tool_output(val)
                if text:
                    return truncate_tool_result(text)
    return ""


def _duration_ms_from_step(step: dict[str, Any], info: dict[str, Any]) -> int:
    for container in (info, step):
        for key in ("duration_ms", "durationMs", "elapsed_ms", "elapsedMs"):
            val = container.get(key)
            try:
                ms = int(round(float(val)))
            except (TypeError, ValueError):
                continue
            if ms > 0:
                return ms
        for key in ("duration_seconds", "durationSeconds", "elapsed_seconds"):
            val = container.get(key)
            try:
                ms = int(round(float(val) * 1000.0))
            except (TypeError, ValueError):
                continue
            if ms > 0:
                return ms
    return 0


def _acp_text_content(block: Any) -> str:
    if isinstance(block, str):
        return block
    if not isinstance(block, dict):
        return ""
    if block.get("type") == "text":
        return str(block.get("text") or "")
    inner = block.get("content")
    if isinstance(inner, dict):
        return _acp_text_content(inner)
    return str(block.get("text") or "")


def _acp_tool_args(update: dict[str, Any]) -> dict[str, Any]:
    """Extract tool arguments from an ACP ``tool_call`` / ``tool_call_update`` payload."""
    out: dict[str, Any] = {}
    for key in ("rawInput", "args", "parameters", "arguments", "input"):
        val = update.get(key)
        if isinstance(val, dict) and val:
            out = dict(val)
            break
        if isinstance(val, str) and val.strip():
            text = val.strip()
            if text.startswith("{"):
                try:
                    parsed = json.loads(text)
                    if isinstance(parsed, dict):
                        out = parsed
                        break
                except ValueError:
                    pass
            out = {"raw": text}
            break
    # Fallback to ACP locations when rawInput/args omits a file path.
    locations = update.get("locations")
    if isinstance(locations, list) and not any(
        out.get(k) not in (None, "") for k in ("Path", "AbsolutePath", "TargetFile", "file_path", "path", "SearchPath", "SearchDirectory", "DirectoryPath")
    ):
        for item in locations:
            if isinstance(item, dict):
                p = str(item.get("path") or "").strip()
                if p:
                    # agy sometimes prefixes Windows paths in locations with a leading '/' (e.g. '/C:/Users/...')
                    if len(p) >= 3 and p[0] == "/" and p[2] == ":":
                        p = p[1:]
                    out["path"] = p
                    break
    return out


def _acp_tool_result(update: dict[str, Any]) -> str:
    """Extract truncated result text from an ACP ``tool_call_update``."""
    parts: list[str] = []
    content = update.get("content")
    if isinstance(content, list):
        for item in content:
            if not isinstance(item, dict):
                continue
            kind = str(item.get("type") or "")
            if kind == "content":
                text = _acp_text_content(item.get("content"))
                if text:
                    parts.append(text)
            elif kind == "text":
                text = str(item.get("text") or "")
                if text:
                    parts.append(text)
            elif kind == "diff":
                path = str(item.get("path") or "").strip()
                if path:
                    parts.append(f"Updated {path}")
    if parts:
        return truncate_tool_result("\n".join(parts))
    raw = update.get("rawOutput")
    if raw not in (None, ""):
        text = _flatten_tool_output(raw)
        if text:
            return truncate_tool_result(text)
    return ""


def _acp_plan_status(entries: Any) -> str:
    if not isinstance(entries, list) or not entries:
        return ""
    total = 0
    done = 0
    current = ""
    for row in entries:
        if not isinstance(row, dict):
            continue
        total += 1
        st = str(row.get("status") or "").lower()
        if st in ("done", "completed"):
            done += 1
        elif st == "in_progress" and not current:
            current = str(row.get("content") or row.get("title") or "").strip()
    if total == 0:
        return ""
    if done >= total:
        return f"Plan complete ({done}/{total})"
    return f"Plan {done}/{total} · {current}" if current else f"Plan {done}/{total}"


def _unwrap_tool_call(name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Unwrap agy's generic ``call_mcp_tool`` wrapper so Ducky shows the real tool name
    (e.g. ``workspace_edit_file``) and its real arguments, enabling file-edit diff cards."""
    if name == "call_mcp_tool" and isinstance(args, dict):
        tool_name = str(args.get("ToolName") or args.get("tool_name") or "").strip()
        server = str(args.get("ServerName") or args.get("server_name") or "").strip()
        if tool_name:
            inner = args.get("Arguments") if "Arguments" in args else args.get("arguments")
            if isinstance(inner, str):
                text = inner.strip()
                if text.startswith("{"):
                    try:
                        parsed = json.loads(text)
                        inner = parsed if isinstance(parsed, dict) else {"raw": text}
                    except ValueError:
                        inner = {"raw": text}
                else:
                    inner = {"raw": text} if text else {}
            elif not isinstance(inner, dict):
                inner = {} if inner is None else {"raw": inner}
            display = f"{server}/{tool_name}" if server and server != "uefn" else _normalize_tool_name(tool_name)
            return display, dict(inner)
    if name == "ducky_call_tool" and isinstance(args, dict) and str(args.get("name") or "").strip():
        inner = args.get("arguments")
        return _normalize_tool_name(str(args["name"])), dict(inner) if isinstance(inner, dict) else {}
    return name, args


def _status_from_internal_tool(name: str, args: dict[str, Any]) -> str | None:
    """Turn agy's internal UI-status tools into Ducky status lines instead of noisy tool cards."""
    if name == "update_focus":
        focus = str(args.get("focus") or "").strip()
        return focus or ""
    if name == "update_steps":
        steps = args.get("steps")
        if not isinstance(steps, list) or not steps:
            return ""
        total = 0
        done = 0
        current = ""
        for row in steps:
            if not isinstance(row, dict):
                continue
            total += 1
            st = str(row.get("status") or "").lower()
            if st == "done":
                done += 1
            elif st == "in_progress" and not current:
                current = str(row.get("title") or "").strip()
        if total == 0:
            return ""
        if done >= total:
            return f"Plan complete ({done}/{total})"
        return f"Plan {done}/{total} · {current}" if current else f"Plan {done}/{total}"
    return None


def _is_tool_step(kind: str, step: dict[str, Any], info: dict[str, Any]) -> bool:
    if kind in _IGNORED_STEP_TYPES or kind in _THOUGHT_STEP_TYPES or kind in _RESPONSE_STEP_TYPES:
        return False
    if kind in _TOOL_STEP_TYPES:
        return True
    if str(step.get("tool_name") or info.get("name") or info.get("tool_name") or "").strip():
        return True
    return any(
        info.get(k) not in (None, "", {}, [])
        for k in ("parameters", "arguments", "args", "input", "output", "result", "error")
    )


class AgyStream:
    """Parses ``agy -p --output-format stream-json`` into Ducky's live panel events and
    persisted block format (matching Claude Code / Codex 1:1):

    - Live stream: ``text_delta``, ``thinking``, ``status``, positionally paired ``tool`` / ``tool_done``
    - Persisted ``blocks``: interleaved ``thinking``, ``text``, and ``tool_call`` blocks
      (with ``arguments``, ``started``, ``duration_ms``, ``result: {ok, data, hint}``, ``status``,
      and ``file_edit``), while ``trailing_text()`` holds the final reply after the last tool.
    """

    _FLUSH_CHARS = 800
    _FLUSH_SECS = 0.16

    def __init__(self, conv_id: str, run_id: str, push: Any, *, model: str = "") -> None:
        self.conv_id, self.run_id, self.push = conv_id, run_id, push
        self.model = (model or "").strip()
        self.text_parts: list[str] = []
        self.final_text = ""
        self.blocks: list[dict[str, Any]] = []
        self._seg_text: list[str] = []
        self._seg_thinking: list[str] = []
        self._thought_started_at = 0.0
        self._thought_ended_at = 0.0
        self._thought_window_start = 0.0
        self.session_id = ""
        self.active = True
        self.error_text = ""
        self.usage: dict[str, Any] = {}
        # Active tools keyed by step_index / toolCallId; kept in sync with _open for watch_stall.
        self._open: dict[str, str] = {}
        self._tools: dict[str, dict[str, Any]] = {}
        self._closed: set[str] = set()
        # Positional chip queue (the panel pairs one open `tool` chip with the next `tool_done`).
        self._shown_tool: str | None = None
        self._tool_queue: list[str] = []
        # Per-step delta tracking so non-delta DONE snapshots neither duplicate nor go blank.
        self._delta_text_steps: set[str] = set()
        self._delta_thought_steps: set[str] = set()
        self._last_text_step = ""
        # Delta coalescing so rapid token deltas never saturate the WebView message pump.
        self._delta_buf: list[str] = []
        self._delta_kind = "text_delta"
        self._delta_last_flush = 0.0
        self._tool_turn_count = 0
        self._last_step_context_tokens = 0
        self._acp_context_limit = 0
        self._last_status = ""
        self.last_seen = time.monotonic()

    def mark_turn_start(self) -> None:
        """Mark the start of a model thinking window (prompt sent or tools finished)."""
        self._thought_window_start = time.monotonic()

    def _emit(self, event: dict[str, Any]) -> None:
        payload = {**event, "conv_id": self.conv_id}
        if self.run_id:
            payload["run_id"] = self.run_id
        self.push(payload)

    # ── delta coalescing ────────────────────────────────────────────────

    def _queue_delta(self, kind: str, text: str) -> None:
        if not text:
            return
        if kind != self._delta_kind:
            self.flush_stream()
            self._delta_kind = kind
        self._delta_buf.append(text)
        now = time.monotonic()
        if (
            sum(len(t) for t in self._delta_buf) >= self._FLUSH_CHARS
            or now - self._delta_last_flush >= self._FLUSH_SECS
        ):
            self.flush_stream()

    def flush_stream(self) -> None:
        """Push buffered text/thinking as one event (ordering-safe before tools)."""
        if not self._delta_buf:
            self._delta_last_flush = time.monotonic()
            return
        text = "".join(self._delta_buf)
        self._delta_buf = []
        self._delta_last_flush = time.monotonic()
        self._emit({"type": self._delta_kind, "text": text})

    def _text(self, chunk: str, *, step_id: str = "") -> None:
        if not chunk:
            return
        if self._seg_thinking and self._thought_ended_at <= 0.0:
            self._thought_ended_at = time.monotonic()
        self._thought_window_start = 0.0
        if step_id and self._last_text_step and step_id != self._last_text_step:
            if self.text_parts and not self.text_parts[-1].endswith("\n"):
                self.text_parts.append("\n\n")
            if self._seg_text and not self._seg_text[-1].endswith("\n"):
                self._seg_text.append("\n\n")
                self._queue_delta("text_delta", "\n\n")
        if step_id:
            self._last_text_step = step_id
        self.text_parts.append(chunk)
        self._seg_text.append(chunk)
        self._queue_delta("text_delta", chunk)

    def _thinking(self, chunk: str) -> None:
        if not chunk:
            return
        if not self._seg_thinking:
            self._thought_started_at = (
                self._thought_window_start if self._thought_window_start > 0.0 else time.monotonic()
            )
            self._thought_window_start = 0.0
        self._thought_ended_at = 0.0
        self._seg_thinking.append(chunk)
        self._queue_delta("thinking", chunk)

    def _pop_thinking_block(self) -> dict[str, Any] | None:
        thinking = "".join(self._seg_thinking).strip()
        started = self._thought_started_at
        ended = self._thought_ended_at or time.monotonic()
        self._seg_thinking = []
        self._thought_started_at = 0.0
        self._thought_ended_at = 0.0
        if not thinking:
            return None
        block: dict[str, Any] = {"type": "thinking", "text": thinking}
        if started > 0.0:
            block["duration_ms"] = max(1, int(round((ended - started) * 1000)))
        return block

    # ── persisted blocks (Claude Code / Codex 1:1 format) ───────────────

    def _flush_segments(self) -> None:
        """Move buffered reasoning/narration into blocks before a tool call."""
        thinking_block = self._pop_thinking_block()
        if thinking_block is not None:
            self.blocks.append(thinking_block)
        text = "".join(self._seg_text).strip()
        if text:
            self.blocks.append({"type": "text", "text": text})
        self._seg_text = []

    def trailing_text(self) -> str:
        """Narration after the last tool call — the turn's final answer text."""
        return "".join(self._seg_text).strip()

    def finalize_blocks(self) -> list[dict[str, Any]]:
        """Persist trailing thinking; trailing text stays out as message content."""
        self.flush_stream()
        thinking_block = self._pop_thinking_block()
        if thinking_block is not None:
            self.blocks.append(thinking_block)
        return self.blocks

    # ── positional tool chip pairing ────────────────────────────────────

    def _push_tool_start(self, tool_id: str) -> None:
        self.flush_stream()
        info = self._tools.get(tool_id) or {}
        name = str(info.get("name") or "tool")
        args = info.get("arguments") if isinstance(info.get("arguments"), dict) else {}
        self._emit(
            {
                "type": "tool",
                "text": f"⚙ {name}",
                "tool": {"name": name, "arguments": args, "status": "pending"},
            }
        )
        self._shown_tool = tool_id

    def _push_tool_done(
        self,
        tool_id: str,
        *,
        failed: bool,
        result_text: str,
        explicit_ms: int = 0,
    ) -> None:
        self.flush_stream()
        info = self._tools.pop(tool_id, None) or {}
        self._open.pop(tool_id, None)
        name = str(info.get("name") or "tool")
        args = info.get("arguments") if isinstance(info.get("arguments"), dict) else {}
        started = float(info.get("started_at") or 0.0)
        ended = float(info.get("ended_at") or 0.0) or time.monotonic()
        if explicit_ms > 0:
            ms = explicit_ms
        elif started > 0:
            ms = max(1, int(round((ended - started) * 1000)))
        else:
            ms = 0
        status = "error" if failed else "success"
        tool_payload: dict[str, Any] = {
            "name": name,
            "arguments": args,
            "status": status,
            "durationMs": ms,
            "result": result_text,
            "hint": "",
        }
        if not failed:
            try:
                try:
                    from backend.plugin_api import file_edit_meta_for_stream
                except ImportError:  # app older than backend.plugin_api
                    from frontend.ui_web.verse_editor.agent_sync import file_edit_meta_for_stream

                file_edit = file_edit_meta_for_stream(name, args, result_text)
                if file_edit:
                    tool_payload["fileEdit"] = file_edit
            except Exception:
                pass
        block: dict[str, Any] = {
            "type": "tool_call",
            "id": tool_id,
            "name": name,
            "arguments": args,
            "started": float(info.get("started_wall") or 0.0),
            "duration_ms": ms,
            "result": {"ok": not failed, "data": result_text, "hint": ""},
            "status": status,
        }
        if "fileEdit" in tool_payload:
            block["file_edit"] = tool_payload["fileEdit"]
        self.blocks.append(block)
        self._emit(
            {
                "type": "tool_done",
                "text": f"⚙ {name} · {status}" + (f" · {ms}ms" if ms else ""),
                "success": not failed,
                "tool": tool_payload,
            }
        )
        if not self._open:
            self._thought_window_start = time.monotonic()

    def _resolve_tool(
        self,
        tool_id: str,
        *,
        failed: bool,
        result_text: str,
        explicit_ms: int = 0,
    ) -> None:
        if tool_id == self._shown_tool:
            self._push_tool_done(tool_id, failed=failed, result_text=result_text, explicit_ms=explicit_ms)
            self._shown_tool = None
            self._show_next_queued()
        elif tool_id in self._tool_queue and tool_id in self._tools:
            self._tools[tool_id]["held"] = (failed, result_text, explicit_ms)
            self._tools[tool_id]["ended_at"] = time.monotonic()
            self._open.pop(tool_id, None)

    def _show_next_queued(self) -> None:
        """Open the next queued chip; close it at once when its result already arrived."""
        while self._shown_tool is None and self._tool_queue:
            tool_id = self._tool_queue.pop(0)
            if tool_id not in self._tools:
                continue
            self._push_tool_start(tool_id)
            held = self._tools.get(tool_id, {}).get("held")
            if held:
                self._push_tool_done(tool_id, failed=held[0], result_text=held[1], explicit_ms=held[2])
                self._shown_tool = None

    def finish_unresolved_tools(self, *, cancelled: bool) -> None:
        """Close any chips still open when the turn ends so nothing spins forever."""
        self.flush_stream()
        note = "Cancelled before the tool finished." if cancelled else "Turn ended before the tool reported a result."
        leftovers = ([self._shown_tool] if self._shown_tool else []) + list(self._tool_queue)
        self._tool_queue = []
        for tool_id in leftovers:
            if tool_id is None or tool_id not in self._tools:
                continue
            if tool_id != self._shown_tool:
                self._push_tool_start(tool_id)
            held = self._tools[tool_id].get("held")
            if held:
                failed, text, explicit_ms = held
            else:
                failed, text, explicit_ms = True, note, 0
            self._push_tool_done(tool_id, failed=failed, result_text=text, explicit_ms=explicit_ms)
            self._shown_tool = None
        self._open.clear()

    # ── event ingestion ─────────────────────────────────────────────────

    def on_line(self, line: str) -> None:
        self.last_seen = time.monotonic()
        try:
            data = json.loads((line or "").strip())
        except ValueError:
            return
        if not isinstance(data, dict):
            return
        et = str(data.get("event") or data.get("type") or "").lower()
        body = data.get(et) if isinstance(data.get(et), dict) else data
        sid = str(data.get("conversation_id") or body.get("conversation_id") or "")
        if sid and et in ("init", "result"):
            self.session_id = sid
        model = str(body.get("model") or data.get("model") or "").strip()
        if model:
            self.model = model
        if et == "init":
            label = f"Antigravity initialized · {self.model}" if self.model else "Antigravity initialized…"
            self._emit({"type": "status", "text": label})
            return
        if et == "step_update":
            self._step(body)
        elif et == "error":
            err = data.get("error")
            msg = err.get("message") if isinstance(err, dict) else err
            self.error_text = str(msg or data.get("message") or "").strip() or self.error_text
        elif et == "result":
            self.flush_stream()
            usage = body.get("usage")
            if isinstance(usage, dict):
                self._ingest_usage(usage, body)
            status = str(body.get("status") or "SUCCESS").upper()
            if status not in ("SUCCESS", "OK", "DONE"):
                err = body.get("error")
                msg = err.get("message") if isinstance(err, dict) else err
                self.error_text = str(msg or body.get("message") or f"Antigravity stopped: {body.get('status')}")
            resp = body.get("response") if body is not data else data.get("result")
            if isinstance(resp, str) and resp.strip():
                self.final_text = resp.strip()
                if not self.text_parts:
                    self._text(self.final_text)
                    self.flush_stream()
            if not self.error_text:
                self._emit({"type": "status", "text": "Finishing up"})

    def _ingest_step_usage(self, usage: Any) -> None:
        if not isinstance(usage, dict) or not usage:
            return
        inp = _num(usage, "input_tokens", "prompt_tokens")
        cache_read = _num(usage, "cache_read_tokens", "cached_input_tokens", "cache_read_input_tokens")
        cache_write = _num(usage, "cache_write_tokens", "cache_creation_input_tokens")
        window = inp + cache_read + cache_write
        if window > 0:
            self._last_step_context_tokens = window

    def _ingest_usage(self, usage: dict[str, Any], body: dict[str, Any]) -> None:
        inp = _num(usage, "input_tokens", "prompt_tokens")
        out = _num(usage, "output_tokens", "completion_tokens")
        cache_read = _num(usage, "cache_read_tokens", "cached_input_tokens", "cache_read_input_tokens")
        cache_write = _num(usage, "cache_write_tokens", "cache_creation_input_tokens")
        num_turns = _num(body, "num_turns", "turns") or max(1, self._tool_turn_count + 1)
        if self._last_step_context_tokens > 0:
            context_tokens = self._last_step_context_tokens
        else:
            try:
                try:
                    from backend.plugin_api import estimate_context_window_tokens
                except ImportError:
                    from frontend.ui_web.token_usage import estimate_context_window_tokens

                context_tokens = estimate_context_window_tokens(
                    inp, cache_read, cache_write, num_turns=num_turns
                )
            except Exception:
                context_tokens = max(inp, cache_read)
        payload: dict[str, Any] = {
            "input_tokens": inp,
            "output_tokens": out,
            "cache_read_tokens": cache_read,
            "cache_write_tokens": cache_write,
            "context_tokens": context_tokens,
            "cost_usd": None,
            "num_turns": num_turns,
            "model": self.model,
        }
        limit = (
            _num(usage, "context_window", "context_limit")
            or _num(body, "context_window", "context_limit")
            or _inferred_context_limit(self.model)
        )
        if limit:
            payload["context_limit"] = limit
        self.usage = payload

    def _step(self, step: dict[str, Any]) -> None:
        sid = str(step.get("step_index", ""))
        kind = str(step.get("step_type") or "").strip().lower()
        state = str(step.get("state") or "").strip().upper()
        info = step.get("tool_info") if isinstance(step.get("tool_info"), dict) else {}

        # Always skip control/system steps so they never show up as fake 0ms tool cards.
        if kind in _IGNORED_STEP_TYPES:
            return

        # Reasoning / thought steps (streamed as thinking, persisted as thinking blocks).
        if kind in _THOUGHT_STEP_TYPES:
            delta = str(
                step.get("thinking_delta")
                or step.get("thought_delta")
                or step.get("text_delta")
                or ""
            )
            if delta:
                if sid:
                    self._delta_thought_steps.add(sid)
                self._thinking(delta)
            elif state in _DONE_STATES and sid not in self._delta_thought_steps:
                full = str(
                    step.get("thinking")
                    or step.get("thought")
                    or step.get("thought_summary")
                    or step.get("thinking_text")
                    or step.get("summary")
                    or step.get("content")
                    or step.get("text")
                    or ""
                ).strip()
                if full:
                    self._thinking(full)
            return

        # Assistant response steps (may also carry thinking_delta alongside text_delta).
        if kind in _RESPONSE_STEP_TYPES:
            self._ingest_step_usage(step.get("usage"))
            thought_delta = str(step.get("thinking_delta") or step.get("thought_delta") or "")
            if thought_delta:
                if sid:
                    self._delta_thought_steps.add(sid)
                self._thinking(thought_delta)
            elif state in _DONE_STATES and sid not in self._delta_thought_steps:
                self._thinking(
                    str(
                        step.get("thinking")
                        or step.get("thought")
                        or step.get("thought_summary")
                        or step.get("thinking_text")
                        or ""
                    ).strip()
                )
            delta = str(step.get("text_delta") or "")
            if delta:
                if sid:
                    self._delta_text_steps.add(sid)
                self._text(delta, step_id=sid)
            elif state in _DONE_STATES and sid not in self._delta_text_steps:
                full = str(step.get("text") or step.get("response") or "")
                if full:
                    self._text(full, step_id=sid)
            return

        # Ignore unknown non-tool metadata steps (prevents empty `{}` / `0ms` ghost cards).
        if not _is_tool_step(kind, step, info):
            return

        raw_name = str(step.get("tool_name") or info.get("name") or info.get("tool_name") or kind or "tool")
        name = _normalize_tool_name(raw_name)
        tool_id = sid or f"tool-{len(self._tools) + len(self._closed)}"
        if tool_id in self._closed:  # agy may repeat a finished step's last update
            return

        args = _parse_tool_args(step, info)
        name, args = _unwrap_tool_call(name, args)
        name, args = normalize_native_tool(name, args)

        internal_status = _status_from_internal_tool(name, args)
        if internal_status is not None:
            if internal_status and internal_status != self._last_status:
                self._last_status = internal_status
                self._emit({"type": "status", "text": internal_status})
            if state in _DONE_STATES:
                self._closed.add(tool_id)
            return

        if tool_id not in self._tools:
            # Flush any preceding thinking/narration into blocks so tools break out cleanly.
            self.flush_stream()
            self._flush_segments()
            self._tool_turn_count += 1
            self._open[tool_id] = name
            self._tools[tool_id] = {
                "name": name,
                "arguments": args,
                "started_at": time.monotonic(),
                "started_wall": time.time(),
            }
            if self._shown_tool is None:
                self._push_tool_start(tool_id)
            else:
                self._tool_queue.append(tool_id)
        else:
            # Merge richer tool name / late-arriving parameters on subsequent ACTIVE/DONE updates.
            entry = self._tools[tool_id]
            upgraded_mcp = entry.get("name") == "call_mcp_tool" and name != "call_mcp_tool"
            if name and (not entry.get("name") or entry.get("name") in ("tool", "call_mcp_tool")):
                entry["name"] = name
                self._open[tool_id] = name
            if upgraded_mcp:
                entry["arguments"] = args
            elif args:
                existing = entry.get("arguments")
                if not isinstance(existing, dict) or not existing:
                    entry["arguments"] = args
                else:
                    entry["arguments"] = {**existing, **args}
            entry["name"], entry["arguments"] = normalize_native_tool(entry["name"], entry["arguments"])

        entry = self._tools.get(tool_id)
        if entry is not None and state not in _DONE_STATES and not entry.get("seeded"):
            entry["seeded"] = seed_before_edit(entry["name"], entry["arguments"])

        if state in _DONE_STATES:
            self._closed.add(tool_id)
            failed = state in _FAIL_STATES or bool(info.get("is_error") or step.get("is_error"))
            result_text = _extract_tool_result(step, info)
            explicit_ms = _duration_ms_from_step(step, info)
            self._resolve_tool(
                tool_id,
                failed=failed,
                result_text=result_text,
                explicit_ms=explicit_ms,
            )

    # ── ACP notification ingestion (``agy acp``) ────────────────────────

    def _acp_tool_update(self, update: dict[str, Any]) -> None:
        tool_id = str(update.get("toolCallId") or "").strip() or f"tool-{len(self._tools) + len(self._closed)}"
        if tool_id in self._closed:
            return
        raw_name = str(update.get("name") or update.get("title") or update.get("kind") or "tool")
        name = _normalize_tool_name(raw_name)
        args = _acp_tool_args(update)
        name, args = _unwrap_tool_call(name, args)
        name, args = normalize_native_tool(name, args)

        status = str(update.get("status") or "").strip().lower()
        done = status in ("completed", "done", "failed", "error", "cancelled", "canceled")
        failed = status in ("failed", "error", "cancelled", "canceled")

        internal_status = _status_from_internal_tool(name, args)
        if internal_status is not None:
            if internal_status and internal_status != self._last_status:
                self._last_status = internal_status
                self._emit({"type": "status", "text": internal_status})
            if done:
                self._closed.add(tool_id)
            return

        if tool_id not in self._tools:
            self.flush_stream()
            self._flush_segments()
            self._tool_turn_count += 1
            self._open[tool_id] = name
            self._tools[tool_id] = {
                "name": name,
                "arguments": args,
                "started_at": time.monotonic(),
                "started_wall": time.time(),
            }
            if self._shown_tool is None:
                self._push_tool_start(tool_id)
            else:
                self._tool_queue.append(tool_id)
        else:
            entry = self._tools[tool_id]
            upgraded_mcp = entry.get("name") == "call_mcp_tool" and name != "call_mcp_tool"
            if name and (not entry.get("name") or entry.get("name") in ("tool", "call_mcp_tool")):
                entry["name"] = name
                self._open[tool_id] = name
            if upgraded_mcp:
                entry["arguments"] = args
            elif args:
                existing = entry.get("arguments")
                if not isinstance(existing, dict) or not existing:
                    entry["arguments"] = args
                else:
                    entry["arguments"] = {**existing, **args}
            entry["name"], entry["arguments"] = normalize_native_tool(entry["name"], entry["arguments"])

        entry = self._tools.get(tool_id)
        if entry is not None and not done and not entry.get("seeded"):
            entry["seeded"] = seed_before_edit(entry["name"], entry["arguments"])

        if done:
            self._closed.add(tool_id)
            result_text = _acp_tool_result(update)
            self._resolve_tool(tool_id, failed=failed, result_text=result_text)

    def on_notification(self, method: str, params: dict[str, Any]) -> None:
        """Ingest JSON-RPC notifications from ``agy acp`` (``session/update``)."""
        self.last_seen = time.monotonic()
        if method != "session/update" or not self.active:
            return
        sid = str(params.get("sessionId") or "")
        if self.session_id and sid and sid != self.session_id:
            return
        update = params.get("update")
        if not isinstance(update, dict):
            return
        kind = str(update.get("sessionUpdate") or "").strip()
        if kind == "agent_thought_chunk":
            self._thinking(_acp_text_content(update.get("content")))
        elif kind == "agent_message_chunk":
            self._text(_acp_text_content(update.get("content")))
        elif kind in ("tool_call", "tool_call_update"):
            self._acp_tool_update(update)
        elif kind == "usage_update":
            used = _num(update, "used")
            size = _num(update, "size")
            if used > 0:
                self._last_step_context_tokens = used
            if size > 0:
                self._acp_context_limit = size
        elif kind == "plan":
            label = _acp_plan_status(update.get("entries"))
            if label and label != self._last_status:
                self._last_status = label
                self._emit({"type": "status", "text": label})

    def ingest_acp_prompt_result(self, response: dict[str, Any]) -> None:
        """Populate ``self.usage`` from an ACP ``session/prompt`` response."""
        if not isinstance(response, dict):
            return
        raw = response.get("usage")
        if not isinstance(raw, dict):
            meta = response.get("_meta")
            raw = meta.get("usage") if isinstance(meta, dict) else None
        if not isinstance(raw, dict) or not raw:
            return
        inp = _num(raw, "inputTokens", "input_tokens")
        out = _num(raw, "outputTokens", "output_tokens")
        cache_read = _num(raw, "cachedReadTokens", "cache_read_tokens")
        cache_write = _num(raw, "cachedWriteTokens", "cache_write_tokens")
        num_turns = _num(raw, "numTurns", "num_turns") or max(1, self._tool_turn_count + 1)
        context_tokens = self._last_step_context_tokens or (inp + cache_read + cache_write)
        payload: dict[str, Any] = {
            "input_tokens": inp,
            "output_tokens": out,
            "cache_read_tokens": cache_read,
            "cache_write_tokens": cache_write,
            "context_tokens": context_tokens,
            "cost_usd": None,
            "num_turns": num_turns,
            "model": self.model,
        }
        limit = self._acp_context_limit or _inferred_context_limit(self.model)
        if limit:
            payload["context_limit"] = limit
        self.usage = payload


def _cfg(settings: Any = None) -> dict[str, Any]:
    try:
        if settings is None:
            try:
                from backend.plugin_api import PanelSettings
            except ImportError:  # app older than backend.plugin_api
                from frontend.settings import PanelSettings

            settings = PanelSettings.load()
        return coding_agent_cfg(settings, AGENT_ID)
    except Exception:
        return {}


def acp_mcp_servers(host_config_path: str) -> list[dict[str, Any]]:
    """Ducky's MCP servers as ACP ``session/new`` ``mcpServers``. ``agy acp`` never reads
    ``~/.gemini/config/mcp_config.json`` (Dec 2026, agy 1.5.25), and a per-session list carries
    this chat's own identity env, so no shared file and no race between chats."""
    try:
        servers = json.loads(Path(host_config_path).read_text(encoding="utf-8")).get("mcpServers") or {}
    except (OSError, ValueError, AttributeError, TypeError):
        return []
    out: list[dict[str, Any]] = []
    for name, server in servers.items() if isinstance(servers, dict) else ():
        if not isinstance(server, dict) or not server.get("command"):
            continue  # ponytail: stdio only; Ducky's servers are all stdio
        out.append({
            "name": str(name),
            "command": str(server["command"]),
            "args": [str(a) for a in server.get("args") or []],
            "env": [{"name": str(k), "value": str(v)} for k, v in (server.get("env") or {}).items()],
        })
    return out


def _refuse_permission(method: str, params: dict[str, Any]) -> dict[str, Any]:
    if method != "session/request_permission":
        raise AcpMethodNotFound(f"Unsupported ACP client method: {method}")
    # ponytail: auto-approve off refuses every ask (as headless `agy -p` did); a panel prompt if people want one.
    return {"outcome": {"outcome": "cancelled"}}


def acp_turn(*, binary: str, cwd: str, env: dict[str, str], conv_id: str, run_id: str, push: Any,
             model: str, effort: str, prompt_text: str, session_id: str, auto_approve: bool, add_dir: str,
             extra_dirs: list[str], extra_args: str, cancel: threading.Event | None,
             timeout_s: float, mcp_servers: list[dict[str, Any]] | None = None) -> CodingAgentLaunchResult:
    """One turn on Google's ``agy acp``: thoughts, full tool args and usage stream live."""
    state = AgyStream(conv_id, run_id, push, model=model)
    stop = threading.Event()
    stalled = watch_stall(state, stop, cancel)
    client = JsonRpcStdioClient(
        argv=build_acp_argv(binary=binary, auto_approve=auto_approve, add_dir=add_dir,
                            extra_dirs=extra_dirs, extra_args=extra_args),
        cwd=cwd, env_extra=env, notification_handler=state.on_notification,
        request_handler=_refuse_permission, cancel=stop)
    deadline = time.monotonic() + timeout_s if timeout_s > 0 else None

    def short() -> float:
        limit = time.monotonic() + _HANDSHAKE_TIMEOUT_S
        return min(limit, deadline) if deadline else limit

    sid = (session_id or "").strip()
    status, error = "done", ""
    try:
        client.request("initialize", {
            "protocolVersion": ACP_PROTOCOL_VERSION,
            "clientCapabilities": {"fs": {"readTextFile": False, "writeTextFile": False}, "terminal": False},
            "clientInfo": {"name": "UEFN-Ducky", "version": "1"},
        }, deadline=short())
        where = str(Path(cwd).resolve()) if cwd else os.getcwd()
        if sid:
            client.request("session/resume", {"sessionId": sid, "cwd": where, "mcpServers": mcp_servers or []},
                           deadline=short())
        else:
            sid = str(client.request("session/new", {"cwd": where, "mcpServers": mcp_servers or []},
                                     deadline=short()).get("sessionId") or "")
            if not sid:
                raise AcpProtocolError("Antigravity session/new returned no sessionId")
        state.session_id = sid
        mid = (model or "").strip()
        if mid and mid.lower() not in ("auto", "default"):
            client.request("session/set_model", {"sessionId": sid, "modelId": mid}, deadline=short())
        eff = _normalize_effort(effort)
        if eff and not _model_has_effort_suffix(mid):
            try:
                client.request("session/set_config_option",
                               {"sessionId": sid, "configId": "thought_level", "value": eff}, deadline=short())
            except AcpRemoteError:
                pass  # a level this model lacks (e.g. xhigh on Claude): it keeps its own default
        state.mark_turn_start()
        response = client.request("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": prompt_text}]},
                                  deadline=deadline, cancel_session_id=sid)
        state.ingest_acp_prompt_result(response)
        if str(response.get("stopReason") or "") == "cancelled":
            status, error = "cancelled", "Cancelled"
    except AcpCancelled as exc:
        status, error = "cancelled", str(exc)
    except AcpTimeout as exc:
        status, error = "timeout", f"{LABEL} timed out ({exc})."
    except (AcpError, OSError) as exc:
        status, error = "error", str(exc).strip() or f"{LABEL} failed."
        if session_id and any(m in error.lower() for m in STALE_SESSION_MARKERS):
            sid = ""
    finally:
        stop.set()
        client.close()
    state.active = False
    state.finish_unresolved_tools(cancelled=status == "cancelled")
    blocks = state.finalize_blocks()
    streamed_all = "".join(state.text_parts).strip()
    reply = state.trailing_text() or ("" if blocks else streamed_all)
    out = CodingAgentLaunchResult(ok=status == "done", upstream_session_id=sid, reply_text=reply,
                                  output_tail="" if status == "done" else client.stderr_tail[-4000:],
                                  error=error, status=status, streamed=bool(streamed_all) or bool(blocks),
                                  usage=state.usage, blocks=blocks)
    out.stalled = stalled.is_set()  # type: ignore[attr-defined]
    return out


class AntigravityAdapter:
    id = AGENT_ID
    label = LABEL
    capabilities = CodingAgentCapabilities(terminal_agent=True, chat_api=False, a2a=True, mcp_inject=True,
                                           needs_api_key=False, needs_cli=True, resume=True)

    def detect(self, settings: Any) -> CodingAgentInfo:
        cfg = _cfg(settings)
        enabled = bool(cfg.get("enabled", True))
        override = str(cfg.get("cli_path") or "")
        path = agy_cli.resolve_bin(override)
        logged_in: bool | None = None
        rows: list[dict[str, str]] = []
        if path:
            logged_in, rows = agy_cli.account_models(path)
            status = f"Found: {path} · " + {True: "logged in", False: "not logged in"}.get(
                logged_in, "sign-in state unknown")
        else:
            agy_cli.install_in_background()
            status = agy_cli.install_status() or "Antigravity CLI not found — Ducky is downloading it from Google."
        info = CodingAgentInfo(id=self.id, label=self.label, enabled=enabled, available=bool(path) and enabled,
                               status=status, cli_path=path or override,
                               default_args=str(cfg.get("default_args") or ""), capabilities=self.capabilities,
                               models=[dict(AUTO_ROW), *[r for r in rows if r["id"] != "auto"]])
        info.logged_in = logged_in  # type: ignore[attr-defined]
        return info

    def launch(self, *, prompt: str, system_prompt: str, cwd: str, conv_id: str, model: str,
               mcp_config_path: str, extra_args: str, cli_path: str, env: dict[str, str], push: Any,
               session_id: str = "", run_id: str = "", cancel: threading.Event | None = None,
               timeout_s: float = 0.0, image_paths: list[str] | None = None, **_kw: Any) -> CodingAgentLaunchResult:
        binary = agy_cli.resolve_bin(cli_path)
        if not binary:
            push({"type": "status", "text": "Downloading the Antigravity CLI from Google…", "conv_id": conv_id, "run_id": run_id})
            agy_cli.install()
            binary = agy_cli.resolve_bin(cli_path)
            if not binary:
                return CodingAgentLaunchResult(ok=False, status="error",
                                               error=agy_cli.install_status() or "Antigravity could not be installed.")
        child_env = dict(env or {})
        effort = str(child_env.pop(_EFFORT_ENV, "") or "")
        run_env = child_env
        mcp_servers = acp_mcp_servers(mcp_config_path) if mcp_config_path else []
        folder = prompt_dir(conv_id)
        img_suffix, img_dirs = _image_prompt_suffix(image_paths, conv_id)
        full_prompt = prompt + img_suffix
        auto = bool(_cfg().get("auto_approve", True))
        tails: list[str] = []

        def run(sid: str, note: str = "") -> CodingAgentLaunchResult:
            out = acp_turn(binary=binary, cwd=cwd, env=run_env, conv_id=conv_id, run_id=run_id, push=push,
                           model=model, effort=effort, session_id=sid, auto_approve=auto,
                           prompt_text=build_prompt(folder, system_prompt, note + full_prompt, resumed=bool(sid)),
                           add_dir=str(folder), extra_dirs=img_dirs, extra_args=extra_args, cancel=cancel,
                           timeout_s=timeout_s, mcp_servers=mcp_servers)
            tails[:] = [str(getattr(out, "output_tail", "") or "")]
            return out

        def user_stopped() -> bool:
            return cancel is not None and cancel.is_set()

        push({"type": "status", "text": "Starting Antigravity…", "conv_id": conv_id, "run_id": run_id})
        sid = (session_id or "").strip()
        result = run(sid)
        if getattr(result, "stalled", False) and not user_stopped():
            push({"type": "status", "text": "Antigravity went quiet. Starting it again in a fresh conversation…",
                  "conv_id": conv_id, "run_id": run_id})
            result = run("", recover_note(conv_id))  # once: a fresh conversation, never a wedged chat
            if getattr(result, "stalled", False) and not user_stopped():
                result.ok, result.status, result.error = False, "error", STALLED
            return result
        if result.ok or user_stopped():
            return result
        texts = (result.error or "", *tails)
        if any(agy_cli.signed_out(t) for t in texts):
            agy_cli.forget_models()
            result.status, result.error = "needs_login", NEEDS_LOGIN
            return result
        if any(is_limit_error(t) for t in texts):
            result.error = LIMITED
            return result
        if sid and not result.reply_text and not getattr(result, "blocks", None):
            result = run("", recover_note(conv_id))  # agy lost that conversation: once more as a new one
        return result


# ── Settings → LLMs → Google → Antigravity: Log in (code box), like Claude Code ──

def login(cwd: str = "", cli_path: str = "", push: Any = None, **_kw: Any) -> dict[str, Any]:
    return agy_cli.start_login(cli_path or str(_cfg().get("cli_path") or ""))


def login_submit(code: str = "", cwd: str = "", cli_path: str = "", **_kw: Any) -> dict[str, Any]:
    out = agy_cli.submit_code(code)
    if out.get("logged_in"):
        _refresh()
    return out


def login_status(cwd: str = "", cli_path: str = "", **_kw: Any) -> dict[str, Any]:
    return agy_cli.login_status()


def login_cancel(**_kw: Any) -> dict[str, Any]:
    return agy_cli.cancel_login()


def logout(cwd: str = "", cli_path: str = "", **_kw: Any) -> dict[str, Any]:
    out = agy_cli.logout(cli_path or str(_cfg().get("cli_path") or ""))
    _refresh()
    return out


def _refresh() -> None:
    agy_cli.refresh_agents()


# ── "Antigravity logins" table (core's account hooks) ──
# The table's Log in (and Log in another account): Google opens in the person's own browser and
# the plugin's code box pops up (ui/agy_login.js asks popup_state); the table spins until signed in.
# ponytail: agy keeps one Google sign-in per PC, so every row is that sign-in; per-account homes
# via `--gemini-dir` if people want two Google accounts.

def account_env(config_dir: str | None) -> dict[str, str]:
    return {}


def account_browser_login(config_dir: str | None) -> dict[str, Any]:
    out = agy_cli.start_login(str(_cfg().get("cli_path") or ""))
    if not out.get("ok"):
        return {"error": out.get("error") or "Could not start the Antigravity sign-in."}
    agy_cli._login["popup"] = True
    return {"message": "Sign in with Google in your browser, then paste the code in the box."}


def account_status(config_dir: str | None) -> dict[str, Any]:
    binary = agy_cli.resolve_bin(str(_cfg().get("cli_path") or ""))
    if not binary:
        return {"loggedIn": False, "error": agy_cli.install_status() or "Antigravity isn't installed yet."}
    if agy_cli.popup_state()["open"]:
        return {"loggedIn": False, "pending": True}
    # Asked fresh (about 3 s): a sign-in made anywhere else (a terminal, another app) shows on
    # the table's Refresh, and a change re-reads the model picker's list, cached 10 minutes.
    before = agy_cli._models.get("signed_in") if agy_cli._models.get("bin") == binary else None
    state, _rows = agy_cli.account_models(binary, force=True)
    if state != before:
        _refresh()
    return {"loggedIn": state is True}


def account_usage(config_dir: str | None) -> list[dict[str, Any]]:
    binary = agy_cli.resolve_bin(str(_cfg().get("cli_path") or ""))
    return (agy_cli.account_usage(binary) if binary else None) or []


def popup_submit(code: str = "") -> dict[str, Any]:
    out = agy_cli.submit_code(code)
    if out.get("logged_in"):
        _refresh()
    return out


def account_logout(config_dir: str | None) -> None:
    logout()


