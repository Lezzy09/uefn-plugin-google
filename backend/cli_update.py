"""Keep the Gemini CLI current for Ducky-only users."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

_BIN = "gemini"
_NPM_PKG = "@google/gemini-cli"
_DEFAULT_PANEL_PORT = 4200
_VERSION_RE = re.compile(r"(\d+(?:\.\d+)+)")
_REQUIRED_RE = re.compile(
    r"does not support this model;\s*version\s+(\d+(?:\.\d+)+)\s+or newer",
    re.I,
)
_MISSING_MARKERS = (
    "is not recognized",
    "no such file or directory",
    "cannot find the path",
    "not found in path",
)
# A half-written npm install: the CLI dies loading its own bundled files, before any auth.
# e.g. "Failed to parse default sandbox policy: Error: ENOENT ... bundle\policies\sandbox-default.toml"
_BROKEN_RE = re.compile(
    r"failed to parse default sandbox policy|gemini-cli[\\/]+bundle[\\/]+\S*\b.*enoent"
    r"|enoent[^\n]*gemini-cli[\\/]+bundle[\\/]",
    re.I,
)
BROKEN_INSTALL = "Gemini CLI is broken on this PC: reinstall failed"
_update_lock = threading.Lock()
_busy = False
_last: dict[str, Any] = {}
_log = logging.getLogger(__name__)


def plugin_package_version() -> str:
    path = Path(__file__).resolve().parent.parent / "plugin.json"
    try:
        return str(json.loads(path.read_text(encoding="utf-8")).get("version") or "")
    except (OSError, json.JSONDecodeError, TypeError):
        return ""


def parse_version_tuple(text: str) -> tuple[int, ...] | None:
    m = _VERSION_RE.search(text or "")
    if not m:
        return None
    try:
        return tuple(int(p) for p in m.group(1).split("."))
    except ValueError:
        return None


def is_cli_too_old_error(*chunks: str) -> bool:
    text = "\n".join(c or "" for c in chunks)
    if _REQUIRED_RE.search(text):
        return True
    low = text.lower()
    return "does not support this model" in low and "update" in low


def is_cli_missing_error(*chunks: str) -> bool:
    low = "\n".join(c or "" for c in chunks).lower()
    return any(m in low for m in _MISSING_MARKERS)


def is_broken_install_error(*chunks: str) -> bool:
    """The installed CLI is missing its own bundled files (an interrupted npm update)."""
    return bool(_BROKEN_RE.search("\n".join(c or "" for c in chunks)))


def error_line(text: str) -> str:
    """The line worth showing from npm or CLI output (the first that names an error)."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    for ln in lines:
        if re.search(r"\berr(or)?\b|enoent|failed", ln, re.I):
            return ln[:300]
    return lines[0][:300] if lines else ""


def should_heal_launch(*chunks: str) -> bool:
    return is_cli_too_old_error(*chunks) or is_cli_missing_error(*chunks) or is_broken_install_error(*chunks)


def resolve_bin(override: str = "") -> str:
    try:
        from backend.plugin_api import which_cli
    except ImportError:  # app older than backend.plugin_api
        from backend.agent.coding_agents.base import which_cli

    return which_cli(_BIN, override)


def stamp_path() -> Path:
    try:
        from backend.plugin_api import default_app_data_dir
    except ImportError:  # app older than backend.plugin_api
        from frontend.settings import default_app_data_dir

    return default_app_data_dir() / "coding_agents" / "gemini_cli.json"


def read_stamp() -> dict[str, Any]:
    try:
        data = json.loads(stamp_path().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def write_stamp(data: dict[str, Any]) -> None:
    path = stamp_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def status_text() -> str:
    if _busy:
        return "Updating Gemini CLI…"
    return str(_last.get("message") or "")


def _env() -> dict[str, str]:
    try:
        try:
            from backend.plugin_api import env_with_fresh_path, refresh_process_path
        except ImportError:  # app older than backend.plugin_api
            from frontend.ui_web.terminal.path_env import env_with_fresh_path, refresh_process_path

        refresh_process_path()
        return env_with_fresh_path()
    except Exception:
        return dict(os.environ)


def hidden_run_kwargs() -> dict[str, Any]:
    """No console. npm.cmd still flashes — call npm through npm_argv()."""
    if os.name != "nt":
        return {}
    info = subprocess.STARTUPINFO()
    info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    info.wShowWindow = 0
    return {
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0),
        "startupinfo": info,
    }


def npm_argv(npm: str, args: list[str]) -> list[str]:
    """node.exe + npm-cli.js. npm.cmd is a batch file and opens a console."""
    bases: list[Path] = [Path(npm).parent]
    found = shutil.which("node")
    if found:
        bases.append(Path(found).parent)
    seen: set[str] = set()
    for base in bases:
        key = str(base).lower()
        if key in seen:
            continue
        seen.add(key)
        node = base / "node.exe"
        if not node.is_file():
            alt = base / "node"
            node = alt if alt.is_file() else node
        cli = base / "node_modules" / "npm" / "bin" / "npm-cli.js"
        if node.is_file() and cli.is_file():
            return [str(node), str(cli), *args]
    return [npm, *args]


def _run(argv: list[str], *, timeout_s: float) -> subprocess.CompletedProcess[str]:
    kwargs: dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "timeout": timeout_s,
        "encoding": "utf-8",
        "errors": "replace",
        "env": _env(),
    }
    kwargs.update(hidden_run_kwargs())
    return subprocess.run(argv, **kwargs)


def read_cli_version(binary: str) -> str:
    if not (binary or "").strip():
        return ""
    try:
        proc = _run([binary, "--version"], timeout_s=20)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    tup = parse_version_tuple((proc.stdout or "") + "\n" + (proc.stderr or ""))
    return ".".join(str(p) for p in tup) if tup else ""


def _npm_install() -> dict[str, Any]:
    try:
        from backend.plugin_api import which_cli
    except ImportError:  # app older than backend.plugin_api
        from backend.agent.coding_agents.base import which_cli

    npm = which_cli("npm") or which_cli("npm.cmd")
    if not npm:
        return {"ok": False, "error": "npm not found — Ducky cannot install Gemini CLI without Node.js"}
    try:
        proc = _run(npm_argv(npm, ["install", "-g", _NPM_PKG]), timeout_s=300)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "error": str(exc)}
    if proc.returncode != 0:
        return {"ok": False, "error": (proc.stderr or proc.stdout or "npm install failed").strip()}
    return {"ok": True}


def update_cli(override: str = "") -> dict[str, Any]:
    global _busy, _last
    skip = install_skip_reason()
    if skip:
        # Every way in (plugin load, a launch with no Gemini CLI) ends here, so
        # a second instance never runs `npm install -g` into the person's npm.
        return {"ok": False, "error": f"this Ducky instance does not install or update Gemini CLI ({skip})"}
    with _update_lock:
        _busy = True
        try:
            before_bin = resolve_bin(override)
            before = read_cli_version(before_bin) if before_bin else ""
            installed = _npm_install()
            if not installed.get("ok"):
                _last = installed
                return installed
            after_bin = resolve_bin(override) or before_bin
            after = read_cli_version(after_bin) if after_bin else ""
            result = {
                "ok": bool(after_bin),
                "cli_path": after_bin,
                "version_before": before,
                "version_after": after,
                "message": f"Gemini CLI {after}" if after else "Gemini CLI updated",
                "error": "" if after_bin else "Gemini CLI still not found after install/update",
            }
            if result["ok"]:
                write_stamp(
                    {
                        "plugin_version": plugin_package_version(),
                        "cli_version": after,
                        "updated_at": time.time(),
                        "ok": True,
                    }
                )
            _last = result
            return result
        finally:
            _busy = False


def sandbox_skip_reason() -> str:
    """Why this Ducky must not install or update Gemini CLI on its own ("" = it may).

    A sandboxed test build (own LOCALAPPDATA/USERPROFILE, panel port 4300) has
    no update stamp, so every plugin load ran `npm install -g @google/gemini-cli`
    into the person's real global npm. Core decides what counts as sandboxed;
    an older core without the check falls back to the panel port, which every
    sandboxed build moves off 4200.
    """
    try:
        try:
            from backend.plugin_api import auto_apply_skip_reason
        except ImportError:  # app older than backend.plugin_api
            from frontend.ide_apply import auto_apply_skip_reason
    except Exception:
        return _panel_port_reason()
    try:
        return str(auto_apply_skip_reason() or "")
    except Exception:
        return _panel_port_reason()


def _panel_port_reason() -> str:
    port = (os.environ.get("UEFN_DUCKY_PANEL_PORT") or "").strip()
    if port and port != str(_DEFAULT_PANEL_PORT):
        return f"panel port {port} is not the default {_DEFAULT_PANEL_PORT}"
    return ""


def install_skip_reason() -> str:
    """Why this Ducky must not run `npm install -g @google/gemini-cli` ("" = it may)."""
    if os.environ.get("DUCKY_SKIP_CLI_UPDATE"):
        return "DUCKY_SKIP_CLI_UPDATE is set"
    return sandbox_skip_reason()


def needs_plugin_load_update() -> bool:
    if not resolve_bin():
        return True
    stamp = read_stamp()
    if not stamp.get("ok"):
        return True
    return str(stamp.get("plugin_version") or "") != plugin_package_version()


def schedule_cli_update_on_plugin_load() -> None:
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return
    reason = install_skip_reason()
    if reason:
        _log.info("Gemini CLI auto-update skipped: %s", reason)
        return
    try:
        if not needs_plugin_load_update():
            return
    except Exception:
        return

    def _worker() -> None:
        try:
            update_cli("")
        except Exception:
            pass

    threading.Thread(target=_worker, name="gemini-cli-update", daemon=True).start()
