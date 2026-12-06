"""Gemini CLI adapter — headless ``gemini -p`` + stream-json events.

Install: ``npm install -g @google/gemini-cli``. Auth via ``GEMINI_API_KEY``
(from the Google gateway API key) or an existing Gemini CLI login.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import threading
import time
from pathlib import Path
from typing import Any

try:
    from backend.plugin_api import (
        CodingAgentCapabilities,
        CodingAgentInfo,
        CodingAgentLaunchResult,
        which_cli,
    )
except ImportError:  # app older than backend.plugin_api
    from backend.agent.coding_agents.base import (
        CodingAgentCapabilities,
        CodingAgentInfo,
        CodingAgentLaunchResult,
        which_cli,
    )
try:
    from backend.plugin_api import finalize_cli_turn, truncate_tool_result
except ImportError:  # app older than backend.plugin_api
    from backend.agent.coding_agents.cli_shared import finalize_cli_turn, truncate_tool_result
try:
    from backend.plugin_api import run_streaming_process
except ImportError:  # app older than backend.plugin_api
    from backend.agent.coding_agents.proc_exec import run_streaming_process
try:
    from backend.plugin_api import coding_agent_cfg
except ImportError:  # app older than backend.plugin_api
    from backend.agent.coding_agents.settings_helpers import coding_agent_cfg

from .native_tools import normalize_native_tool, seed_before_edit

_GEMINI_INSTALL = "npm install -g @google/gemini-cli"


#: The CLI's own aliases: it resolves each to the newest model the signed-in account may use,
#: so a Google login (no API key, no models.list) still has a picker that never goes stale.
CLI_ALIAS_ROWS = (
    {"id": "auto", "name": "Auto", "provider": "Gemini CLI"},
    {"id": "pro", "name": "Pro", "provider": "Gemini CLI"},
    {"id": "flash", "name": "Flash", "provider": "Gemini CLI"},
    {"id": "flash-lite", "name": "Flash Lite", "provider": "Gemini CLI"},
)


def _gemini_cli_model_rows() -> list[dict[str, str]]:
    """The CLI's own aliases, with or without a key. It used to repeat every API model here
    once a key was saved: people on an API key picked one of those rows and ran Gemini CLI
    without knowing (its 429 retries and per-turn overhead burned their free quota)."""
    return [dict(r) for r in CLI_ALIAS_ROWS]


def _gemini_missing_status() -> str:
    return (
        "Gemini CLI not found — Ducky will install it automatically. "
        "If this stays, send another message or Settings → Store → Update Google. "
        f"Manual fallback: {_GEMINI_INSTALL}"
    )


# ── accounts ────────────────────────────────────────────────────────────
# A login account is its own Gemini CLI home: the CLI reads ``$GEMINI_CLI_HOME/.gemini``
# instead of ``~/.gemini``. Key accounts belong to the ``gemini`` provider (core's list).

HOME_ENV = "GEMINI_CLI_HOME"
SHARED_DIRS = ("extensions", "commands", "tmp", "history")
SHARED_FILES = ("settings.json", "GEMINI.md")
_CREDS = ("oauth_creds.json", "google_accounts.json")


def _dot_gemini(config_dir: str | Path | None) -> Path:
    """The account's ``.gemini`` folder. Core passes None for ``default``: the CLI's own home."""
    home = config_dir or os.environ.get(HOME_ENV) or Path.home()
    return Path(home) / ".gemini"


def account_env(config_dir: str | None) -> dict[str, str]:
    """Environment that runs ``gemini`` as the login kept in ``config_dir`` ({} for ``default``)."""
    if not config_dir:
        return {}
    folder = _dot_gemini(config_dir)
    folder.mkdir(parents=True, exist_ok=True)
    try:
        try:
            from backend.plugin_api import share_config
        except ImportError:  # app older than backend.plugin_api
            from backend.agent.accounts import share_config

        share_config(Path.home() / ".gemini", folder, SHARED_DIRS, SHARED_FILES)
    except Exception:
        pass  # ponytail: older core without accounts.py; the login still works unshared.
    return {HOME_ENV: str(config_dir)}


def account_login(config_dir: str | None) -> dict[str, Any]:
    """Gemini CLI has no ``auth login``: its first interactive run asks for the Google login."""
    from .cli_update import resolve_bin

    return {"argv": [resolve_bin("") or "gemini"], "env": account_env(config_dir)}


def account_status(config_dir: str | None) -> dict[str, Any]:
    folder = _dot_gemini(config_dir)
    status: dict[str, Any] = {"loggedIn": (folder / "oauth_creds.json").is_file()}
    try:
        email = json.loads((folder / "google_accounts.json").read_text(encoding="utf-8")).get("active")
        if status["loggedIn"] and isinstance(email, str) and email:
            status["email"] = email
    except Exception:
        pass
    if not status["loggedIn"]:
        from .gemini_auth import install_state, login_state

        # Log in's install of a missing CLI first (the app waits for it, then signs in by
        # itself), else the pending / error of a browser sign-in, else why the install failed.
        install = install_state()
        status.update(install if install.get("installing") else login_state(folder) or install)
        return status
    from .gemini_auth import NO_ACCESS, sign_in_refused

    reason = sign_in_refused(folder)
    if reason:
        # Signed in, but Google refuses this account (personal accounts, June 2026):
        # the row says so instead of a green Default, and sign-in is no way forward.
        status.update(access="none", error=NO_ACCESS, signIn="unavailable", reason=reason)
    return status


def account_browser_login(config_dir: str | None) -> dict[str, Any]:
    """Settings → Log in: Google sign-in in the browser, no terminal tab."""
    from .gemini_auth import start_browser_login

    return start_browser_login(config_dir)


def is_gemini_logged_in() -> bool:
    """A Google login in the CLI's home, or an API key it can run on (env or the saved Google key)."""
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return True
    own = account_status(None)
    if own.get("loggedIn") and own.get("access") != "none":
        return True
    return bool(pick_gemini_key({})[1])


def account_logout(config_dir: str | None) -> None:
    for name in _CREDS:
        try:
            (_dot_gemini(config_dir) / name).unlink()
        except OSError:
            pass
    from .gemini_auth import _refresh_agents, clear_access

    clear_access(_dot_gemini(config_dir))
    _refresh_agents()


# "Quota exceeded for quota metric …", "429 Too Many Requests", "RESOURCE_EXHAUSTED",
# "You have exhausted your capacity on this model", "Rate limit exceeded".
_LIMIT_RE = re.compile(
    r"quota exceeded|resource[_ ]exhausted|\b429\b|too many requests|rate limit"
    r"|exhausted your (?:daily )?(?:quota|capacity)",
    re.I,
)


def is_limit_error(text: str) -> bool:
    return isinstance(text, str) and bool(_LIMIT_RE.search(text))


# Keeps "rate limit" and "429" so is_limit_error still reads it (core's account switch).
KEY_RATE_LIMITED = (
    "This Gemini key hit Google's rate limit (429). Free keys allow only a few requests a "
    "minute: wait a minute and send again, pick a Flash model, or add another key in "
    "Settings → LLMs → Google. This chat runs through Gemini CLI, which uses many more tokens "
    "per message than the API: to use the API directly, pick the model under Google in the "
    "model picker."
)
# A chat left on a Gemini CLI row from when it repeated the API models (before 1.0.47).
API_MODEL_ON_CLI = (
    "This chat runs through Gemini CLI. For fewer tokens per message, pick this model under "
    "Google in the model picker (the direct API)."
)
LOGIN_RATE_LIMITED = (
    "This Google account hit its Gemini rate limit (429). Wait a minute and send again, or "
    "add an API key in Settings → LLMs → Google."
)
# What the CLI says when --resume names a session it no longer has.
STALE_SESSION_MARKERS = ("session not found", "no session", "invalid session", "could not find session",
                         "error resuming session", "no previous sessions")


def pick_gemini_key(env: dict[str, str]) -> tuple[str, str]:
    """(key account id, key) for this turn; ``("", "")`` when a login account or a key is already set."""
    if env.get("GEMINI_API_KEY") or env.get(HOME_ENV):
        return "", ""
    try:
        try:
            from backend.plugin_api import accounts
        except ImportError:  # app older than backend.plugin_api
            from backend.agent import accounts

        acc = accounts.pick_account("gemini")
        key = (accounts.account_key("gemini", acc) or "").strip()
        if key:
            return acc, key
    except Exception:
        pass
    try:
        try:
            from backend.plugin_api import get_key
        except ImportError:  # app older than backend.plugin_api
            from backend.agent.secrets import get_key

        return "default", (get_key("gemini") or "").strip()
    except Exception:
        return "", ""


def note_key_limit(account_id: str, *texts: Any) -> None:
    """A turn on this key hit its quota: the next turn moves to the next key."""
    if not account_id or not any(is_limit_error(t) for t in texts if t):
        return
    try:
        try:
            from backend.plugin_api import mark_exhausted
        except ImportError:  # app older than backend.plugin_api
            from backend.agent.accounts import mark_exhausted

        mark_exhausted("gemini", account_id)
    except Exception:
        pass


KEY_URL = "https://aistudio.google.com/apikey"
PERSONAL_LOGIN_REFUSED = (
    "Google no longer lets personal Google accounts use Gemini CLI (since June 2026). "
    f"Add a free Gemini API key instead ({KEY_URL}) in Settings → LLMs → Google → Add API key: "
    "Gemini CLI then runs on the key. Company (paid Code Assist) accounts still sign in."
)


def personal_login_refused(*chunks: str) -> bool:
    """Google refused a free personal login (IneligibleTierError / UNSUPPORTED_CLIENT)."""
    low = "\n".join(c or "" for c in chunks).lower()
    return "ineligibletiererror" in low or "no longer supported for gemini code assist for individuals" in low


def run_env(env: dict[str, str], key: str, *, auto_approve: bool) -> dict[str, str]:
    """A chat run's environment. With a key: the key. Without one: the Google login
    (``GOOGLE_GENAI_USE_GCA``), else headless runs exit 41 "Please set an Auth method".
    Auto-approve also trusts the folder, else the CLI drops ``-y`` ("current folder is
    not trusted") and every tool call is refused headless."""
    out = dict(env)
    if key:
        out["GEMINI_API_KEY"] = key
    elif not out.get("GEMINI_API_KEY") and not out.get("GOOGLE_API_KEY"):
        out["GOOGLE_GENAI_USE_GCA"] = "true"
    if auto_approve:
        out["GEMINI_CLI_TRUST_WORKSPACE"] = "true"
    return out


#: The longest message kept on the command line; Windows' limit is 32,767 for the whole line.
ARG_PROMPT_MAX = 4000
LONG_PROMPT_ARG = "Do what the message above asks."
# One line of plain ASCII words and punctuation: the only text that survives cmd.exe unchanged.
_PLAIN_ARG_RE = re.compile(r"[\w .,:;?!'()/+=@#-]{1,%d}" % ARG_PROMPT_MAX, re.ASCII)


def split_gemini_prompt(system_prompt: str, prompt: str) -> tuple[str, str]:
    """(``-p`` text, stdin text). ``gemini -p X`` with piped stdin S answers "S\\n\\nX", so the
    system prompt rides stdin and the message stays the question; a long message goes too."""
    system = (system_prompt or "").strip()
    if _PLAIN_ARG_RE.fullmatch(prompt):
        return prompt, system  # "" still closes stdin: the CLI never waits on an open pipe
    # Anything else goes in on stdin. On Windows the CLI is a .cmd launcher and cmd.exe cuts
    # an argument at its first line break (and rewrites quotes, % and ^): a message of more
    # than one line reached the CLI as its first line only, and the turn ended "ok" with no
    # reply. Every message from a Ducky chat is several lines (the notes Ducky puts first).
    return LONG_PROMPT_ARG, (system + "\n\n" + prompt) if system else prompt


def build_gemini_argv(
    *,
    binary: str,
    prompt: str,
    model: str,
    extra_args: str,
    auto_approve: bool = True,
    include_dirs: list[str] | None = None,
    session_id: str = "",
) -> list[str]:
    argv = [binary, "-p", prompt]
    sid = (session_id or "").strip()
    if sid:
        argv.extend(["--resume", sid])
    if auto_approve:
        # -y approves every action, including file writes and shell commands.
        argv.append("-y")
    for directory in include_dirs or []:
        argv.extend(["--include-directories", directory])
    # Ducky's tools only. Gemini merges a project's .gemini/settings.json servers in, and
    # Epic's ModelContextProtocol.GenerateClientConfig writes one with unreal-mcp: a line
    # to the editor past Ducky.
    argv.extend(["--allowed-mcp-server-names", "uefn"])
    argv.extend(["--output-format", "stream-json"])
    mid = (model or "").strip()
    if mid and mid.lower() not in ("default", "auto"):
        argv.extend(["-m", mid])
    extra = (extra_args or "").strip()
    if extra:
        argv.extend(shlex.split(extra, posix=False))
    return argv


def usage_from_stats(stats: dict[str, Any]) -> dict[str, int]:
    """The CLI's result stats in core's usage shape: ``input_tokens`` is the whole prompt and
    ``cache_read_tokens`` the part Google served from its cache (the Gemini API provider's
    shape). The CLI's ``input`` is only the uncached part: reading that alone made the
    Context panel show 2K for a 47K-token request."""
    def num(key: str) -> int:
        try:
            return max(0, int(stats.get(key) or 0))
        except (TypeError, ValueError):
            return 0

    cached = num("cached")
    return {
        "input_tokens": num("input_tokens") or (num("input") + cached),
        "output_tokens": num("output_tokens") or num("output"),
        "cache_read_tokens": cached,
    }


def _normalize_tool_name(raw: str) -> str:
    name = (raw or "").strip()
    for prefix in ("mcp__uefn__", "default_api:", "uefn:"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name or "tool"


def _flatten_tool_result(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return truncate_tool_result(value)
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        if parts:
            return truncate_tool_result("\n".join(parts))
        try:
            return truncate_tool_result(json.dumps(value, ensure_ascii=False))
        except (TypeError, ValueError):
            return truncate_tool_result(str(value))
    if isinstance(value, dict):
        content = value.get("content")
        if isinstance(content, (list, str)):
            flat = _flatten_tool_result(content)
            if flat:
                return flat
        for key in ("text", "output", "result", "message", "error"):
            v = value.get(key)
            if isinstance(v, str) and v.strip():
                return truncate_tool_result(v)
        try:
            return truncate_tool_result(json.dumps(value, ensure_ascii=False))
        except (TypeError, ValueError):
            return truncate_tool_result(str(value))
    return truncate_tool_result(str(value))


def _image_prompt_suffix(image_paths: list[str] | None) -> str:
    if not image_paths:
        return ""
    listed = "\n".join(f"- {p}" for p in image_paths)
    return (
        "\n\nThe user attached image file(s) with this message. Look at each with Ducky's "
        f"`view_image` tool (pass the absolute path):\n{listed}"
    )


class _GeminiStream:
    """Parses ``gemini -p --output-format stream-json`` into Ducky's live panel events and
    persisted block contract (1:1 with Claude Code / Codex / Antigravity)."""

    _FLUSH_CHARS = 800
    _FLUSH_SECS = 0.16

    def __init__(self, conv_id: str, run_id: str, push: Any) -> None:
        self.conv_id = conv_id
        self.run_id = run_id
        self.push = push
        self.text_parts: list[str] = []
        self.final_text = ""
        self.blocks: list[dict[str, Any]] = []
        self._seg_text: list[str] = []
        self._seg_thinking: list[str] = []
        self._thought_started_at = 0.0
        self._thought_ended_at = 0.0
        self._thought_window_start = 0.0
        self.session_id = ""
        self.error_text = ""
        self.usage: dict[str, Any] = {}
        self._tools: dict[str, dict[str, Any]] = {}
        self._open_tools: dict[str, str] = {}
        self._shown_tool: str | None = None
        self._tool_queue: list[str] = []
        self._delta_buf: list[str] = []
        self._delta_kind = "text_delta"
        self._delta_last_flush = 0.0
        self.last_seen = time.monotonic()

    def _emit(self, event: dict[str, Any]) -> None:
        payload = {**event, "conv_id": self.conv_id}
        if self.run_id:
            payload["run_id"] = self.run_id
        self.push(payload)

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
        if not self._delta_buf:
            self._delta_last_flush = time.monotonic()
            return
        text = "".join(self._delta_buf)
        self._delta_buf = []
        self._delta_last_flush = time.monotonic()
        self._emit({"type": self._delta_kind, "text": text})

    def _emit_text(self, chunk: str) -> None:
        if not chunk:
            return
        if self._seg_thinking and self._thought_ended_at <= 0.0:
            self._thought_ended_at = time.monotonic()
        self._thought_window_start = 0.0
        self.text_parts.append(chunk)
        self._seg_text.append(chunk)
        self._queue_delta("text_delta", chunk)

    def _emit_thinking(self, chunk: str) -> None:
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

    def _flush_segments(self) -> None:
        thinking_block = self._pop_thinking_block()
        if thinking_block is not None:
            self.blocks.append(thinking_block)
        text = "".join(self._seg_text).strip()
        if text:
            self.blocks.append({"type": "text", "text": text})
        self._seg_text = []

    def trailing_text(self) -> str:
        return "".join(self._seg_text).strip()

    def finalize_blocks(self) -> list[dict[str, Any]]:
        self.flush_stream()
        thinking_block = self._pop_thinking_block()
        if thinking_block is not None:
            self.blocks.append(thinking_block)
        return self.blocks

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

    def _push_tool_done(self, tool_id: str, *, failed: bool, result_text: str) -> None:
        self.flush_stream()
        info = self._tools.pop(tool_id, None) or {}
        self._open_tools.pop(tool_id, None)
        name = str(info.get("name") or "tool")
        args = info.get("arguments") if isinstance(info.get("arguments"), dict) else {}
        started = float(info.get("started_at") or 0.0)
        ended = float(info.get("ended_at") or 0.0) or time.monotonic()
        ms = max(1, int(round((ended - started) * 1000))) if started > 0 else 0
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
        if not self._open_tools:
            self._thought_window_start = time.monotonic()

    def _resolve_tool(self, tool_id: str, *, failed: bool, result_text: str) -> None:
        if tool_id == self._shown_tool:
            self._push_tool_done(tool_id, failed=failed, result_text=result_text)
            self._shown_tool = None
            self._show_next_queued()
        elif tool_id in self._tool_queue and tool_id in self._tools:
            self._tools[tool_id]["held"] = (failed, result_text)
            self._tools[tool_id]["ended_at"] = time.monotonic()
            self._open_tools.pop(tool_id, None)

    def _show_next_queued(self) -> None:
        while self._shown_tool is None and self._tool_queue:
            tool_id = self._tool_queue.pop(0)
            if tool_id not in self._tools:
                continue
            self._push_tool_start(tool_id)
            held = self._tools.get(tool_id, {}).get("held")
            if held:
                self._push_tool_done(tool_id, failed=held[0], result_text=held[1])
                self._shown_tool = None

    def finish_unresolved_tools(self, *, cancelled: bool) -> None:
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
            failed, text = held if held else (True, note)
            self._push_tool_done(tool_id, failed=failed, result_text=text)
            self._shown_tool = None
        self._open_tools.clear()

    @staticmethod
    def _extract_thought(data: Any) -> str:
        """Thought text from a thought event: plain text keys, a nested dict, or Gemini's
        ``{subject, description}`` thought summary."""
        if isinstance(data, str):
            return data
        if not isinstance(data, dict):
            return ""
        subject = str(data.get("subject") or "").strip()
        description = str(data.get("description") or "").strip()
        if subject or description:
            return f"**{subject}** {description}".strip() if subject else description
        for key in ("content", "text", "thinking", "thought", "delta", "summary", "value"):
            val = data.get(key)
            if isinstance(val, (str, dict)) and val:
                found = _GeminiStream._extract_thought(val)
                if found:
                    return found
        return ""

    @staticmethod
    def _extract_thought_from_message(data: dict[str, Any]) -> str:
        for key in ("thought", "thinking", "reasoning"):
            val = data.get(key)
            if isinstance(val, (str, dict)) and val:
                return _GeminiStream._extract_thought(val)
        return ""

    def on_line(self, line: str) -> None:
        self.last_seen = time.monotonic()
        text = (line or "").strip()
        if not text:
            return
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return
        if not isinstance(data, dict):
            return
        et = str(data.get("type") or "").strip().lower()
        if et == "init":
            sid = str(data.get("session_id") or data.get("sessionId") or "").strip()
            if sid:
                self.session_id = sid
            return
        if et in ("thought", "thinking", "reasoning", "thought_delta", "thinking_delta"):
            chunk = self._extract_thought(data)
            self._emit_thinking(chunk)
            return
        if et == "message":
            role = str(data.get("role") or "assistant").lower()
            if role != "assistant":
                return
            if data.get("thought") is True:  # a thought part: its content is reasoning, not reply
                self._emit_thinking(self._extract_thought(data))
                return
            thought = self._extract_thought_from_message(data)
            if thought:
                self._emit_thinking(thought)
            chunk = str(data.get("content") or data.get("text") or "")
            self._emit_text(chunk)
            return
        if et == "tool_use":
            self.flush_stream()
            self._flush_segments()
            tid = str(data.get("tool_id") or data.get("id") or data.get("call_id") or "") or f"tool-{len(self._tools) + len(self.blocks)}"
            name = _normalize_tool_name(str(data.get("tool_name") or data.get("name") or "tool"))
            args = data.get("parameters") or data.get("arguments") or data.get("args") or {}
            if isinstance(args, str):
                try:
                    parsed = json.loads(args)
                    args = parsed if isinstance(parsed, dict) else {"raw": args}
                except ValueError:
                    args = {"raw": args}
            elif not isinstance(args, dict):
                args = {"raw": args}
            name, args = normalize_native_tool(name, args)
            seed_before_edit(name, args)  # tool_use arrives before Gemini CLI runs the tool
            self._open_tools[tid] = name
            self._tools[tid] = {
                "name": name,
                "arguments": args,
                "started_at": time.monotonic(),
                "started_wall": time.time(),
            }
            if self._shown_tool is None:
                self._push_tool_start(tid)
            else:
                self._tool_queue.append(tid)
            return
        if et == "tool_result":
            tid = str(data.get("tool_id") or data.get("id") or data.get("call_id") or "")
            if not tid:
                tid = self._shown_tool or (self._tool_queue[0] if self._tool_queue else "")
            if not tid or tid not in self._tools:
                # Orphan tool_result without prior tool_use: open + close so pairing stays intact.
                name, _ = normalize_native_tool(_normalize_tool_name(str(data.get("tool_name") or data.get("name") or "tool")), {})
                tid = tid or f"tool-{len(self.blocks)}"
                self.flush_stream()
                self._flush_segments()
                self._tools[tid] = {"name": name, "arguments": {}, "started_at": 0.0, "started_wall": time.time()}
                if self._shown_tool is None:
                    self._push_tool_start(tid)
                else:
                    self._tool_queue.append(tid)
            status_val = str(data.get("status") or "").strip().lower()
            failed = bool(data.get("is_error") or data.get("error") or status_val in ("error", "failed", "failure"))
            raw_res = data.get("output") if data.get("output") not in (None, "") else (
                data.get("content") if data.get("content") not in (None, "") else (
                    data.get("result") if data.get("result") not in (None, "") else data.get("error")
                )
            )
            result_text = _flatten_tool_result(raw_res)
            self._resolve_tool(tid, failed=failed, result_text=result_text)
            return
        if et == "error":
            err = data.get("error")
            msg = err.get("message") if isinstance(err, dict) else (err or data.get("message"))
            msg_str = str(msg or "").strip()
            if msg_str:
                self.error_text = msg_str
            return
        if et == "result":
            self.flush_stream()
            stats = data.get("stats") if isinstance(data.get("stats"), dict) else {}
            if stats:
                self.usage = usage_from_stats(stats)
            resp = str(data.get("response") or "").strip()
            if resp:
                self.final_text = resp
                if not self.text_parts:
                    self._emit_text(resp)
                    self.flush_stream()


class GeminiCliAdapter:
    id = "gemini_cli"
    label = "Gemini CLI"
    capabilities = CodingAgentCapabilities(
        terminal_agent=True,
        chat_api=False,
        a2a=True,
        # launch() puts the host's config in the chat's own CLI home (gemini_home).
        mcp_inject=True,
        needs_api_key=False,
        needs_cli=True,
        resume=True,
    )

    def _auto_approve(self) -> bool:
        try:
            try:
                from backend.plugin_api import PanelSettings
            except ImportError:  # app older than backend.plugin_api
                from frontend.settings import PanelSettings

            cfg = coding_agent_cfg(PanelSettings.load(), self.id)
        except Exception:
            return True
        return bool(cfg.get("auto_approve", True))

    def detect(self, settings: Any) -> CodingAgentInfo:
        cfg = coding_agent_cfg(settings, self.id)
        enabled = bool(cfg.get("enabled", True))
        override = str(cfg.get("cli_path") or "")
        path = which_cli("gemini", override)
        default_args = str(cfg.get("default_args") or "")
        logged_in: bool | None = None
        if path:
            from .cli_update import read_cli_version, status_text

            logged_in = is_gemini_logged_in()
            ver = read_cli_version(path)
            extra = status_text()
            status = f"Found: {path}"
            if ver:
                status += f" · v{ver}"
            status += " · logged in" if logged_in else " · not logged in"
            from .gemini_auth import sign_in_refused

            refused = sign_in_refused(_dot_gemini(None))
            if refused:
                status += f" · sign-in unavailable: {refused}"
            if extra and extra not in status:
                status += f" · {extra}"
            available = enabled
        else:
            status = _gemini_missing_status()
            available = False
        info = CodingAgentInfo(
            id=self.id,
            label=self.label,
            enabled=enabled,
            available=available,
            status=status,
            cli_path=path or override,
            default_args=default_args,
            capabilities=self.capabilities,
            models=_gemini_cli_model_rows(),
        )
        # Unset reads as "no account to sign in to" and showed Gemini Connected with no login.
        info.logged_in = logged_in  # type: ignore[attr-defined]
        # Setup shows only the key field when this is set (Google refused the account).
        info.sign_in_unavailable = refused if path else ""  # type: ignore[attr-defined]
        return info

    def launch(
        self,
        *,
        prompt: str,
        system_prompt: str,
        cwd: str,
        conv_id: str,
        model: str,
        mcp_config_path: str,
        extra_args: str,
        cli_path: str,
        env: dict[str, str],
        push: Any,
        session_id: str = "",
        run_id: str = "",
        cancel: threading.Event | None = None,
        timeout_s: float = 0.0,
        image_paths: list[str] | None = None,
    ) -> CodingAgentLaunchResult:
        full_prompt = prompt + _image_prompt_suffix(image_paths)
        model_id = (model or "").strip()
        if not model_id or model_id.lower() == "default":
            return CodingAgentLaunchResult(
                ok=False,
                error="No Gemini CLI model selected. Pick a concrete model for this chat.",
                status="error",
            )
        from .cli_update import resolve_bin, should_heal_launch, update_cli
        from .gemini_home import TOOLS_NOTE, prepare_home

        binary = resolve_bin(cli_path)
        if not binary:
            push(
                {
                    "type": "status",
                    "text": "Gemini CLI missing — installing automatically…",
                    "conv_id": conv_id,
                    "run_id": run_id,
                }
            )
            upd = update_cli(cli_path)
            binary = resolve_bin(cli_path) or str(upd.get("cli_path") or "")
            if not binary:
                return CodingAgentLaunchResult(
                    ok=False,
                    error=str(upd.get("error") or "Gemini CLI not found and auto-install failed"),
                    status="error",
                )

        # Prefer the Google gateway API key (the picked key account) unless a login account runs.
        key_account, key = pick_gemini_key(env)
        own_home = env.get(HOME_ENV) or ""
        login_dot = _dot_gemini(own_home or None)  # the account's own folder
        env = run_env(env, key, auto_approve=self._auto_approve())
        # The chat's own CLI home: Ducky's tools, a short retry budget, and its sessions.
        home = prepare_home(conv_id, mcp_config_path, None if key else login_dot)
        if home:
            env[HOME_ENV] = home
            system_prompt = f"{system_prompt}\n\n{TOOLS_NOTE}" if (system_prompt or "").strip() else TOOLS_NOTE
        tails: list[str] = []

        def run(sid: str, exe: str) -> CodingAgentLaunchResult:
            # Windows caps a command line at ~32K characters ([Errno 206]): the system prompt
            # (and a long message) go in on stdin, which the CLI puts ahead of the -p text.
            # A resumed session already holds the system prompt: it is not sent again.
            arg_prompt, stdin_prompt = split_gemini_prompt("" if sid else system_prompt, full_prompt)
            argv = build_gemini_argv(
                binary=exe,
                prompt=arg_prompt,
                model=model_id,
                extra_args=extra_args,
                auto_approve=self._auto_approve(),
                # No --include-directories: the CLI describes every folder it is given in
                # each request. With the person's 16 other projects a "Say OK." cost 46,611
                # input tokens, without them 10,261 (measured Nov 11 2026). Ducky's
                # workspace tools already reach those projects.
                session_id=sid,
            )
            state = _GeminiStream(conv_id, run_id, push)
            proc = run_streaming_process(
                argv=argv,
                cwd=cwd,
                env_extra=env,
                conv_id=conv_id,
                on_line=state.on_line,
                timeout_s=timeout_s,
                cancel=cancel,
                stdin_data=stdin_prompt,
            )
            state.finish_unresolved_tools(cancelled=bool(getattr(proc, "cancelled", False)))
            blocks = state.finalize_blocks()
            streamed_all = "".join(state.text_parts).strip()
            reply = state.trailing_text() or ("" if blocks else (streamed_all or state.final_text))
            tails[:] = [proc.stderr_tail or "", proc.raw_tail or "", state.error_text or ""]
            out = finalize_cli_turn(
                proc=proc,
                reply=reply,
                streamed=bool(streamed_all) or bool(blocks),
                blocks=blocks,
                session_id=sid,
                new_session=state.session_id or sid,
                usage=state.usage,
                agent_label="Gemini CLI",
                timeout_s=timeout_s,
                error_text=state.error_text,
                stale_session_markers=STALE_SESSION_MARKERS,
            )
            if state.usage and not getattr(out, "usage", None):
                out.usage = state.usage
            out.output_tail = ""
            return out

        def limited(res: Any) -> bool:
            return any(is_limit_error(t) for t in (res.error or "", *tails) if t)

        on_api_model = bool(key) and model_id.lower() not in {r["id"] for r in CLI_ALIAS_ROWS}
        push({"type": "status", "text": API_MODEL_ON_CLI if on_api_model else "Starting Gemini CLI…",
              "conv_id": conv_id, "run_id": run_id})
        sid = (session_id or "").strip()
        result = run(sid, binary)
        if (not key and home and not result.ok and not limited(result) and not result.reply_text
                and getattr(result, "status", "") in ("error", "needs_login")
                and not personal_login_refused(result.error or "", *tails)):
            # A Google sign-in that doesn't work from the chat's copied home (untested with a
            # company account): once more in the account's own home, as before 1.0.47. That
            # run has no Ducky tools or session, but the chat answers.
            if own_home:
                env[HOME_ENV] = own_home
            else:
                env.pop(HOME_ENV, None)
            home, sid = "", ""
            result = run(sid, binary)
            result.upstream_session_id = ""  # that session lives in another home: never resumed
        if (sid and not result.ok and getattr(result, "status", "") == "error" and not limited(result)
                and not result.reply_text and not getattr(result, "blocks", None)):
            # The CLI no longer has that session (or can't open it): once more as a new one,
            # system prompt included, so the chat never wedges on a dead session id.
            sid = ""
            result = run(sid, binary)
        if result.ok:
            return result
        note_key_limit(key_account, result.error, *tails)
        if personal_login_refused(result.error or "", *tails):
            result.error = PERSONAL_LOGIN_REFUSED
            if not key:  # the login account was refused: its row says so from now on
                from .gemini_auth import NO_ACCESS, _refresh_agents, write_access

                write_access(login_dot, False, NO_ACCESS)
                _refresh_agents()
            return result  # not a stale install: updating the CLI changes nothing
        if limited(result):
            # Said plainly: the CLI's own text is "status: 429 | } | ...[object Object]".
            result.error = KEY_RATE_LIMITED if key else LOGIN_RATE_LIMITED
            return result
        if not should_heal_launch(result.error or "", result.reply_text or "", *tails):
            return result
        push(
            {
                "type": "status",
                "text": "Gemini CLI is stale or missing — updating automatically…",
                "conv_id": conv_id,
                "run_id": run_id,
            }
        )
        upd = update_cli(binary)
        if not upd.get("ok"):
            result.error = (
                (result.error or "")
                + "\n\nDucky tried to update Gemini CLI automatically and failed: "
                + str(upd.get("error") or "unknown")
            )
            return result
        retried = run(sid, resolve_bin(cli_path) or str(upd.get("cli_path") or binary))
        from .cli_update import BROKEN_INSTALL, error_line, is_broken_install_error

        after = (retried.error or "", *tails)
        if not retried.ok and is_broken_install_error(*after):  # once only: never a reinstall loop
            retried.error = f"{BROKEN_INSTALL}: {error_line(chr(10).join(after))}"
        return retried
