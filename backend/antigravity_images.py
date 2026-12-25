"""Pictures made by Antigravity's built-in image-generator subagent (Nano Banana),
on the person's Google sign-in (no API key).

Text to Image, Edit Image, ducky_generate_image and any ducky chat can run
``antigravity_image``: one sandboxed ``agy acp`` turn with no MCP servers
(so it cannot call Ducky tools or ducky_generate_image back) told to invoke its
built-in ``image-generator`` subagent. Antigravity saves the picture under
``~/.gemini/antigravity-cli/brain/<session_id>/``; it is copied into ``output_dir``.
"""

from __future__ import annotations

import json
import mimetypes
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from . import agy_cli
from .agy_acp import (
    ACP_PROTOCOL_VERSION,
    AcpError,
    AcpMethodNotFound,
    AcpTimeout,
    JsonRpcStdioClient,
    build_acp_argv,
)

TOOL = "antigravity_image"
_TIMEOUT_S = 600.0
_HANDSHAKE_TIMEOUT_S = 60.0
_MAX_PROMPT = 4000
_PICTURES = (".png", ".jpg", ".jpeg", ".webp")
_SKIP_DIRS = frozenset({".system_generated", ".user_uploaded"})
_INSTRUCTION = (
    "Make exactly one picture with your built-in image-generator subagent "
    '(invoke_subagent with TypeName="image-generator"), then stop. '
    "Do not run shell commands, edit files, or use any other tool. "
    "Reply with one short line containing the saved image file path when it is done.\n\n"
)
_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[\\/]|/)[^\r\n\"'`<>|*?]+\.(?:png|jpe?g|webp)",
    re.IGNORECASE,
)


def _error(text: str) -> str:
    return "Error: " + text


def brain_root() -> Path:
    """Folder where ``agy acp`` stores per-session brain artifacts and generated pictures."""
    override = os.environ.get("DUCKY_AGY_BRAIN_DIR", "").strip()
    if override:
        return Path(override)
    return Path.home() / ".gemini" / "antigravity-cli" / "brain"


def is_visible() -> bool:
    """Fast local-only visibility check for tool listing (never calls the network or spawns agy).

    Hides ``antigravity_image`` when the CLI is not installed or is known to be signed out.
    A direct call still reaches the tool and returns an actionable error.
    """
    if agy_cli._models.get("bin") and agy_cli._models.get("signed_in") is False:
        return False
    return bool(agy_cli._models.get("bin") or agy_cli.managed_bin().is_file() or shutil.which("agy"))


def _refuse_permission(method: str, params: dict[str, Any]) -> dict[str, Any]:
    if method != "session/request_permission":
        raise AcpMethodNotFound(f"Unsupported ACP client method: {method}")
    return {"outcome": {"outcome": "cancelled"}}


def build_prompt(prompt: str, *, image: str = "", size: str = "") -> str:
    """Prompt sent to the sandboxed Antigravity ACP session for one image."""
    parts = [_INSTRUCTION]
    if image:
        parts.append(
            f"Reference image to edit or start from: {image}\n"
            "Pass this exact reference image path to image-generator so it edits or builds on that picture.\n\n"
        )
    if size:
        parts.append(f"Requested size or aspect ratio: {size}\n\n")
    parts.append("Picture request:\n" + prompt)
    return "".join(parts)


def build_argv(binary: str, image: str = "") -> list[str]:
    """``agy acp`` argv for one sandboxed picture turn (no MCP servers)."""
    add_dir = str(Path(image).resolve().parent) if image else ""
    return build_acp_argv(
        binary=binary,
        auto_approve=True,
        add_dir=add_dir,
        extra_args="--sandbox",
    )


def _same_file(a: Path, b: Path | None) -> bool:
    if b is None:
        return False
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return str(a) == str(b)


def _in_skip_dir(path: Path, root: Path) -> bool:
    try:
        parts = path.relative_to(root).parts[:-1]
    except ValueError:
        parts = path.parts[:-1]
    return any(part in _SKIP_DIRS for part in parts)


def new_pictures(
    root: Path,
    session_id: str,
    since: float,
    *,
    exclude: Path | None = None,
) -> list[Path]:
    """Pictures Antigravity saved since ``since``: in this session's brain folder when present,
    else anywhere under ``root`` (skipping internal and uploaded folders)."""
    folder = root / session_id if session_id and (root / session_id).is_dir() else root
    if not folder.is_dir():
        return []
    found: list[Path] = []
    for path in folder.rglob("*"):
        if _in_skip_dir(path, folder):
            continue
        try:
            if (
                path.suffix.lower() in _PICTURES
                and path.is_file()
                and path.stat().st_mtime >= since - 1
                and not _same_file(path, exclude)
            ):
                found.append(path)
        except OSError:
            continue
    return sorted(found, key=lambda item: item.stat().st_mtime)


def _paths_from_text(text: str, since: float, *, exclude: Path | None = None) -> list[Path]:
    """Fallback: existing image file paths mentioned in Antigravity's reply or tool output."""
    found: list[Path] = []
    seen: set[str] = set()
    for match in _PATH_RE.finditer(text or ""):
        raw = match.group(0).rstrip(".,;:)]}")
        key = os.path.normcase(raw)
        if key in seen:
            continue
        seen.add(key)
        path = Path(raw)
        try:
            if (
                path.suffix.lower() in _PICTURES
                and path.is_file()
                and path.stat().st_mtime >= since - 1
                and not _same_file(path, exclude)
            ):
                found.append(path)
        except OSError:
            continue
    return sorted(found, key=lambda item: item.stat().st_mtime)


def _extract_update_text(update: dict[str, Any]) -> str:
    """Plain text from an ACP ``agent_message_chunk`` or tool result payload."""
    parts: list[str] = []
    content = update.get("content")
    if isinstance(content, dict) and isinstance(content.get("text"), str):
        parts.append(content["text"])
    elif isinstance(content, list):
        for item in content:
            if not isinstance(item, dict):
                continue
            if isinstance(item.get("text"), str):
                parts.append(item["text"])
            inner = item.get("content")
            if isinstance(inner, dict) and isinstance(inner.get("text"), str):
                parts.append(inner["text"])
    raw = update.get("rawOutput")
    if isinstance(raw, str) and raw.strip():
        parts.append(raw)
    elif isinstance(raw, dict):
        try:
            parts.append(json.dumps(raw, ensure_ascii=False))
        except (TypeError, ValueError):
            pass
    return "\n".join(parts)


def _out_dir(output_dir: str) -> Path:
    if str(output_dir or "").strip():
        return Path(output_dir)
    return Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "UEFN-Ducky" / "antigravity" / "images"


def _persist_for_chat(dest: Path, *, prompt: str) -> dict[str, Any] | None:
    """Keep a directly generated picture with the calling chat so its card shows inline."""
    try:
        try:
            from backend.plugin_api import generated_images as gen
        except ImportError:
            from frontend.ui_web import generated_images as gen

        try:
            chat = gen._chat_of_caller()
        except Exception:
            chat = ""
        mime = mimetypes.guess_type(dest.name)[0] or "image/png"
        return gen.save_generated_image(
            dest.read_bytes(),
            prompt=prompt,
            gateway=TOOL,
            model="antigravity image-generator",
            filename=dest.name,
            mime=mime,
            conv_id=chat,
        )
    except Exception:
        return None


def _run_acp_image_turn(
    *,
    binary: str,
    prompt_text: str,
    image: str,
    workdir: str,
    timeout_s: float = _TIMEOUT_S,
) -> tuple[str, str, str, str]:
    """Run one sandboxed ``agy acp`` turn with no MCP servers.

    Returns ``(session_id, reply_text, tool_text, stderr_tail)``.
    """
    reply_chunks: list[str] = []
    tool_chunks: list[str] = []

    def on_notification(method: str, params: dict[str, Any]) -> None:
        if method != "session/update":
            return
        update = params.get("update")
        if not isinstance(update, dict):
            return
        kind = str(update.get("sessionUpdate") or "")
        if kind == "agent_message_chunk":
            content = update.get("content")
            if isinstance(content, dict) and isinstance(content.get("text"), str):
                reply_chunks.append(content["text"])
        elif kind in ("tool_call", "tool_call_update"):
            text = _extract_update_text(update)
            if text:
                tool_chunks.append(text)

    client = JsonRpcStdioClient(
        argv=build_argv(binary, image),
        cwd=workdir,
        notification_handler=on_notification,
        request_handler=_refuse_permission,
    )
    deadline = time.monotonic() + timeout_s
    short = min(time.monotonic() + _HANDSHAKE_TIMEOUT_S, deadline)
    session_id = ""
    try:
        client.request(
            "initialize",
            {
                "protocolVersion": ACP_PROTOCOL_VERSION,
                "clientCapabilities": {"fs": {"readTextFile": False, "writeTextFile": False}, "terminal": False},
                "clientInfo": {"name": "UEFN-Ducky", "version": "1"},
            },
            deadline=short,
        )
        sess = client.request(
            "session/new",
            {"cwd": str(Path(workdir).resolve()), "mcpServers": []},
            deadline=short,
        )
        session_id = str(sess.get("sessionId") or "")
        if not session_id:
            raise AcpError("Antigravity session/new returned no sessionId")
        client.request(
            "session/prompt",
            {"sessionId": session_id, "prompt": [{"type": "text", "text": prompt_text}]},
            deadline=deadline,
            cancel_session_id=session_id,
        )
    finally:
        client.close()
    return session_id, "".join(reply_chunks).strip(), "\n".join(tool_chunks).strip(), client.stderr_tail.strip()


def antigravity_image(
    prompt: str,
    image: str = "",
    size: str = "",
    wait: bool = True,
    output_dir: str = "",
    confirm_spend: bool = False,
) -> Any:
    """Make ONE picture with Antigravity's built-in image-generator (Nano Banana), on your
    Google sign-in (no API key; it counts against your Google AI plan's Antigravity limits).
    Any ducky can call this tool. image (a picture's path) is an optional reference the new
    picture edits or starts from. size (e.g. "1024x1024", "16:9") is optional. Saves the
    picture in output_dir and returns JSON {downloaded:[path]} (and the picture on direct calls)."""
    _ = wait, confirm_spend  # runs on Google AI plan sign-in; no extra API spend
    text = str(prompt or "").strip()
    if not text:
        return _error("prompt is empty")
    if len(text) > _MAX_PROMPT:
        return _error(f"prompt is longer than {_MAX_PROMPT} characters")
    ref = str(image or "").strip()
    ref_path: Path | None = None
    if ref:
        ref_path = Path(ref)
        if not ref_path.is_file():
            return _error(f"the reference picture was not found: {ref}")
        ref = str(ref_path.resolve())
    size_hint = str(size or "").strip()

    from .antigravity_adapter import _cfg, is_limit_error

    cli_override = str(_cfg().get("cli_path") or "")
    binary = agy_cli.resolve_bin(cli_override)
    if not binary:
        return _error("Antigravity CLI not found. Settings > LLMs > Google > Antigravity: press Detect.")
    logged_in, _rows = agy_cli.account_models(binary)
    if logged_in is False:
        return _error("Antigravity is signed out. Settings > LLMs > Google > Antigravity: press Log in.")

    started = time.time()
    prompt_text = build_prompt(text, image=ref, size=size_hint)
    with tempfile.TemporaryDirectory(prefix="ducky-antigravity-image-") as workdir:
        try:
            session_id, reply_text, tool_text, stderr_tail = _run_acp_image_turn(
                binary=binary,
                prompt_text=prompt_text,
                image=ref,
                workdir=workdir,
            )
        except AcpTimeout:
            return _error(f"Antigravity made no picture in {int(_TIMEOUT_S // 60)} minutes")
        except (AcpError, OSError) as exc:
            why = str(exc).strip() or "Antigravity could not make the picture"
            if agy_cli.signed_out(why):
                agy_cli.forget_models()
                return _error("Antigravity is signed out. Settings > LLMs > Google > Antigravity: press Log in.")
            if is_limit_error(why):
                return _error(why[:300])
            return _error(why[:300])

    made = new_pictures(brain_root(), session_id, started, exclude=ref_path)
    if not made:
        made = _paths_from_text(reply_text + "\n" + tool_text, started, exclude=ref_path)
    if not made:
        combined = "\n".join(p for p in (reply_text, stderr_tail) if p)
        if agy_cli.signed_out(combined):
            agy_cli.forget_models()
            return _error("Antigravity is signed out. Settings > LLMs > Google > Antigravity: press Log in.")
        said = " ".join(reply_text.split())[:300]
        if said:
            return _error(f"Antigravity finished without a picture; it said: {said}")
        tail = [line.strip() for line in stderr_tail.splitlines() if line.strip()]
        if tail:
            return _error(tail[-1][:300])
        return _error("Antigravity finished without a picture")

    folder = _out_dir(output_dir)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        src = made[-1]
        dest = folder / f"antigravity-{stamp}{src.suffix.lower()}"
        n = 1
        while dest.exists():
            n += 1
            dest = folder / f"antigravity-{stamp}-{n}{src.suffix.lower()}"
        shutil.copyfile(src, dest)
    except OSError as exc:
        return _error(f"the picture could not be saved: {exc}")

    payload: dict[str, Any] = {
        "ok": True,
        "made": True,
        "path": str(dest).replace("\\", "/"),
        "downloaded": [str(dest)],
        "model": "antigravity image-generator",
        "maker": "Google Antigravity",
    }
    if output_dir:  # a workflow or ducky_generate_image called: it reads the JSON
        return json.dumps(payload)
    try:
        try:
            from backend.plugin_api import model_picture
        except ImportError:
            from backend.tools.core.model_picture import model_picture

        kept = _persist_for_chat(dest, prompt=text)
        view_path = str(dest)
        if kept and kept.get("path"):
            view_path = str(kept["path"])
            payload["path"] = view_path.replace("\\", "/")
            payload["media_url"] = str(kept.get("media_url") or "")
        return [json.dumps(payload), model_picture(view_path)]
    except Exception:  # older host or standalone test without model_picture
        return json.dumps(payload)
