"""Small, dependency-free ACP v1 stdio client for Google's signed ``agy acp``.

Google's Antigravity CLI exposes an official Agent Client Protocol JSON-RPC server on
``agy acp``. Unlike ``agy -p --output-format stream-json`` (which omits thought text),
``agy acp`` streams real ``agent_thought_chunk`` summaries, full tool call arguments and
outputs, live context usage, model/effort selection, and clean session resume.

This module owns only transport concerns: safe argv construction, JSON-RPC 2.0 framing,
notification/reverse-call dispatch, cancellation, and child process cleanup.
"""

from __future__ import annotations

import json
import os
import queue
import shlex
import signal
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

ACP_PROTOCOL_VERSION = 1
_STDERR_TAIL_CHARS = 8_000
_RAW_TAIL_LINES = 40
_CANCEL_GRACE_S = 3.0


class AcpError(RuntimeError):
    """Base class for local Antigravity ACP transport failures."""


class AcpProtocolError(AcpError):
    """The subprocess emitted an invalid ACP/JSON-RPC response."""


class AcpRemoteError(AcpError):
    """The ACP agent returned a JSON-RPC error."""

    def __init__(self, message: str, *, code: int | None = None, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.data = data


class AcpProcessError(AcpError):
    """The ACP child exited before completing the current request."""


class AcpCancelled(AcpError):
    """The caller cancelled the current operation."""


class AcpTimeout(AcpError):
    """The current ACP operation exceeded its deadline."""


class AcpMethodNotFound(AcpError):
    """An ACP reverse request is not implemented by this client."""


def _windows_taskkill_path() -> str:
    """Resolve the OS-owned taskkill binary without trusting ``PATH``."""
    if os.name != "nt":
        return ""
    try:
        import ctypes

        buffer = ctypes.create_unicode_buffer(32_768)
        length = ctypes.windll.kernel32.GetSystemDirectoryW(buffer, len(buffer))
        if 0 < length < len(buffer):
            candidate = Path(buffer.value) / "taskkill.exe"
            if candidate.is_file():
                return str(candidate)
    except (AttributeError, OSError, ValueError):
        pass
    return ""


def _split_extra_args(raw: str) -> list[str]:
    text = (raw or "").strip()
    if not text:
        return []
    parts = shlex.split(text, posix=os.name != "nt")
    out: list[str] = []
    for part in parts:
        if len(part) >= 2 and part[0] == part[-1] and part[0] in ("'", '"'):
            part = part[1:-1]
        out.append(part)
    return out


# Flags accepted by `agy -p` that `agy acp` does not take (so existing user default_args never break launch).
_PRINT_ONLY_VALUE_FLAGS = frozenset({
    "-p",
    "--print",
    "--prompt",
    "--output-format",
    "--input-format",
    "--model",
    "--effort",
    "--conversation",
    "-r",
    "--resume",
    "--mode",
    "--print-timeout",
    "--json-schema",
    "--project",
})
_PRINT_ONLY_BOOL_FLAGS = frozenset({
    "-c",
    "--continue",
    "--disable-slash-commands",
    "--new-project",
})


def _filter_acp_extra_args(raw: str) -> list[str]:
    """Keep user extra_args compatible with ``agy acp``, dropping print-mode-only flags."""
    parts = _split_extra_args(raw)
    out: list[str] = []
    i = 0
    while i < len(parts):
        tok = parts[i]
        key = tok.split("=", 1)[0]
        if key in _PRINT_ONLY_VALUE_FLAGS:
            i += 1 if "=" in tok else 2
            continue
        if key in _PRINT_ONLY_BOOL_FLAGS or tok.lower() == "acp":
            i += 1
            continue
        out.append(tok)
        i += 1
    return out


def build_acp_argv(
    *,
    binary: str,
    auto_approve: bool = True,
    add_dir: str = "",
    extra_dirs: list[str] | None = None,
    extra_args: str = "",
) -> list[str]:
    """Build ``agy acp`` argv using only Google's documented flags."""
    executable = (binary or "").strip()
    if not executable:
        raise ValueError("Antigravity CLI path is empty")
    argv = [executable, "acp"]
    if auto_approve:
        argv.append("--dangerously-skip-permissions")
    seen_dirs: set[str] = set()
    for d in ([add_dir] if add_dir else []) + list(extra_dirs or []):
        ds = str(d or "").strip()
        if ds and ds not in seen_dirs:
            seen_dirs.add(ds)
            argv += ["--add-dir", ds]
    argv.extend(_filter_acp_extra_args(extra_args))
    return argv


class _ReverseCall:
    def __init__(self, request_id: Any, method: str) -> None:
        self.request_id = request_id
        self.method = method
        self.done = threading.Event()
        self.result: Any = None
        self.error: Exception | None = None
        self.cancelled = False


class JsonRpcStdioClient:
    """One-process, one-turn JSON-RPC 2.0 client for ``agy acp`` over stdio."""

    def __init__(
        self,
        *,
        argv: list[str],
        cwd: str,
        env_extra: dict[str, str] | None = None,
        notification_handler: Callable[[str, dict[str, Any]], None] | None = None,
        request_handler: Callable[[str, dict[str, Any]], Any] | None = None,
        cancel: threading.Event | None = None,
    ) -> None:
        self.argv = list(argv)
        self.cwd = cwd
        self.env_extra = dict(env_extra or {})
        self.notification_handler = notification_handler
        self.request_handler = request_handler
        self.cancel = cancel
        self.process: subprocess.Popen[str] | None = None
        self._incoming: queue.Queue[dict[str, Any] | Exception | None] = queue.Queue()
        self._stderr: deque[str] = deque()
        self._stderr_chars = 0
        self._raw_tail: deque[str] = deque(maxlen=_RAW_TAIL_LINES)
        self._write_lock = threading.Lock()
        self._next_id = 1
        self._reverse_calls: dict[Any, _ReverseCall] = {}

    @property
    def stderr_tail(self) -> str:
        return "".join(self._stderr)[-_STDERR_TAIL_CHARS:]

    @property
    def raw_tail(self) -> str:
        return "\n".join(self._raw_tail)

    def start(self) -> subprocess.Popen[str]:
        if self.process is not None:
            return self.process
        env = dict(os.environ)
        for key, value in self.env_extra.items():
            if key:
                env[str(key)] = str(value)
        workdir = self.cwd if self.cwd and os.path.isdir(self.cwd) else os.getcwd()
        kwargs: dict[str, Any] = {
            "cwd": workdir,
            "env": env,
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            kwargs["start_new_session"] = True
        try:
            self.process = subprocess.Popen(self.argv, **kwargs)
        except OSError as exc:
            raise AcpProcessError(f"Could not start Antigravity: {exc}") from exc

        threading.Thread(target=self._read_stdout, name="agy-acp-stdout", daemon=True).start()
        threading.Thread(target=self._read_stderr, name="agy-acp-stderr", daemon=True).start()
        return self.process

    def _read_stdout(self) -> None:
        proc = self.process
        if proc is None:
            self._incoming.put(AcpProcessError("Antigravity process was not started"))
            self._incoming.put(None)
            return
        try:
            for raw in proc.stdout or ():
                line = raw.rstrip("\r\n")
                if not line:
                    continue
                self._raw_tail.append(line)
                try:
                    message = json.loads(line)
                except json.JSONDecodeError:
                    # Ignore stray non-JSON startup/diagnostic lines on stdout.
                    continue
                if isinstance(message, dict):
                    self._incoming.put(message)
        except (OSError, ValueError) as exc:
            self._incoming.put(AcpProcessError(f"Lost Antigravity stdout: {exc}"))
        finally:
            self._incoming.put(None)

    def _read_stderr(self) -> None:
        proc = self.process
        if proc is None:
            return
        try:
            for text in proc.stderr or ():
                self._stderr.append(text)
                self._stderr_chars += len(text)
                while self._stderr and self._stderr_chars > _STDERR_TAIL_CHARS * 2:
                    self._stderr_chars -= len(self._stderr.popleft())
        except (OSError, ValueError):
            pass

    def _send(self, message: dict[str, Any]) -> None:
        if self.process is None or self.process.stdin is None:
            raise AcpProcessError("Antigravity stdin is unavailable")
        encoded = json.dumps(message, ensure_ascii=False, separators=(",", ":"))
        try:
            with self._write_lock:
                self.process.stdin.write(encoded + "\n")
                self.process.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            raise AcpProcessError("Antigravity closed its ACP input") from exc

    def notify(self, method: str, params: dict[str, Any]) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def _begin_reverse_call(self, message: dict[str, Any]) -> None:
        request_id = message.get("id")
        method = str(message.get("method") or "")
        params = message.get("params")
        if not isinstance(params, dict):
            params = {}
        if self.request_handler is None:
            self._send(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            )
            return

        call = _ReverseCall(request_id, method)
        self._reverse_calls[request_id] = call

        def _run() -> None:
            try:
                call.result = self.request_handler(method, params)
            except Exception as exc:
                call.error = exc
            finally:
                call.done.set()

        threading.Thread(target=_run, name="agy-acp-reverse", daemon=True).start()

    def _flush_reverse_calls(self, *, cancel_pending: bool = False) -> None:
        for request_id, call in list(self._reverse_calls.items()):
            if cancel_pending and not call.done.is_set():
                call.cancelled = True
                call.result = {"outcome": {"outcome": "cancelled"}}
                call.done.set()
            if not call.done.is_set():
                continue
            self._reverse_calls.pop(request_id, None)
            if call.cancelled:
                self._send({"jsonrpc": "2.0", "id": request_id, "result": {"outcome": {"outcome": "cancelled"}}})
            elif isinstance(call.error, AcpMethodNotFound):
                self._send(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "error": {"code": -32601, "message": str(call.error)},
                    }
                )
            elif call.error is not None:
                self._send(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "error": {"code": -32603, "message": "Client request failed"},
                    }
                )
            else:
                self._send({"jsonrpc": "2.0", "id": request_id, "result": call.result or {}})

    def request(
        self,
        method: str,
        params: dict[str, Any],
        *,
        deadline: float | None = None,
        cancel_session_id: str = "",
    ) -> dict[str, Any]:
        """Send one JSON-RPC request and pump notifications/reverse calls until it resolves."""
        self.start()
        request_id = self._next_id
        self._next_id += 1
        self._send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
        cancelling = False
        timed_out = False
        cancel_deadline: float | None = None

        while True:
            now = time.monotonic()
            should_cancel = self.cancel is not None and self.cancel.is_set()
            should_timeout = deadline is not None and now >= deadline
            if not cancelling and (should_cancel or should_timeout):
                cancelling = True
                timed_out = bool(should_timeout and not should_cancel)
                cancel_deadline = now + _CANCEL_GRACE_S
                self._flush_reverse_calls(cancel_pending=True)
                if cancel_session_id:
                    try:
                        self.notify(
                            "session/cancel",
                            {
                                "sessionId": cancel_session_id,
                                "_meta": {"cancelTrigger": "timeout" if timed_out else "user"},
                            },
                        )
                    except AcpProcessError:
                        pass
                else:
                    raise (AcpTimeout(f"ACP {method} timed out") if timed_out else AcpCancelled("Cancelled"))

            self._flush_reverse_calls(cancel_pending=cancelling)
            if cancelling and cancel_deadline is not None and now >= cancel_deadline:
                if timed_out:
                    raise AcpTimeout(f"ACP {method} timed out")
                raise AcpCancelled("Cancelled")

            try:
                incoming = self._incoming.get(timeout=0.05)
            except queue.Empty:
                if self.process is not None and self.process.poll() is not None:
                    detail = self.stderr_tail.strip()
                    raise AcpProcessError(detail or f"Antigravity exited with code {self.process.returncode}")
                continue
            if incoming is None:
                detail = self.stderr_tail.strip()
                raise AcpProcessError(detail or "Antigravity closed its ACP output")
            if isinstance(incoming, Exception):
                raise incoming

            if "method" in incoming:
                incoming_method = str(incoming.get("method") or "")
                if "id" in incoming:
                    self._begin_reverse_call(incoming)
                else:
                    incoming_params = incoming.get("params")
                    if not isinstance(incoming_params, dict):
                        incoming_params = {}
                    if self.notification_handler is not None:
                        self.notification_handler(incoming_method, incoming_params)
                continue
            if incoming.get("id") != request_id:
                continue
            error = incoming.get("error")
            if isinstance(error, dict):
                message = str(error.get("message") or "ACP request failed")
                data = error.get("data")
                if data not in (None, ""):
                    detail = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
                    message = f"{message}: {detail}"
                code = error.get("code")
                raise AcpRemoteError(
                    message,
                    code=int(code) if isinstance(code, int) else None,
                    data=data,
                )
            result = incoming.get("result")
            if result is None:
                result = {}
            if not isinstance(result, dict):
                raise AcpProtocolError(f"ACP {method} returned a non-object result")
            if cancelling:
                if timed_out:
                    raise AcpTimeout(f"ACP {method} timed out")
                raise AcpCancelled("Cancelled")
            return result

    def close(self) -> None:
        """Close stdin first, then reap the process and its child tree."""
        proc = self.process
        if proc is None:
            return
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except (OSError, ValueError):
                pass
        if proc.poll() is None:
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self._kill_tree(proc)
        try:
            proc.wait(timeout=3.0)
        except (OSError, subprocess.TimeoutExpired):
            self._kill_tree(proc)

    @staticmethod
    def _kill_tree(proc: subprocess.Popen[str]) -> None:
        if proc.poll() is not None:
            return
        if os.name == "nt":
            taskkill = _windows_taskkill_path()
            if taskkill:
                try:
                    subprocess.run(
                        [taskkill, "/PID", str(proc.pid), "/T", "/F"],
                        check=False,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                        timeout=5,
                    )
                    return
                except (OSError, subprocess.TimeoutExpired):
                    pass
        else:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
                return
            except OSError:
                pass
        try:
            proc.kill()
        except OSError:
            pass
