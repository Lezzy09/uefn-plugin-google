"""antigravity_image: one sandboxed `agy acp` turn on Antigravity's built-in image-generator
subagent (Nano Banana), its picture copied out for any ducky or workflow."""

from __future__ import annotations

import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Any

from backend import agy_cli, antigravity_adapter, antigravity_images
from backend.agy_acp import AcpError, AcpTimeout


def _fake_cli(monkeypatch, *, binary: str = "agy.exe", logged_in: bool | None = True) -> None:
    monkeypatch.setattr(agy_cli, "resolve_bin", lambda _p="": binary)
    monkeypatch.setattr(agy_cli, "account_models", lambda _b, **_kw: (logged_in, []))
    monkeypatch.setattr(antigravity_adapter, "_cfg", lambda _s=None: {})


def test_plugin_manifest_declares_antigravity_image_generator() -> None:
    data = json.loads((Path(__file__).resolve().parent.parent / "plugin.json").read_text(encoding="utf-8"))
    gens = data["contributes"]["automations"]["image_generators"]
    row = next(g for g in gens if g["id"] == "antigravity_image")
    assert row["tool"] == "antigravity_image"
    assert row["credits"] == 0
    assert row.get("paid") is not True
    assert row["image_arg"] == "image"
    assert "Google sign-in" in row["cost"]
    assert any(f["id"] == "size" for f in row.get("config_fields") or [])


def test_argv_uses_sandbox_and_adds_reference_image_dir(tmp_path: Path) -> None:
    ref = tmp_path / "refs" / "duck.png"
    ref.parent.mkdir()
    ref.write_bytes(b"png")
    argv = antigravity_images.build_argv("agy.exe", str(ref))
    assert argv[:3] == ["agy.exe", "acp", "--dangerously-skip-permissions"]
    assert "--sandbox" in argv
    assert argv[argv.index("--add-dir") + 1] == str(ref.resolve().parent)

    plain = antigravity_images.build_argv("agy.exe")
    assert "--add-dir" not in plain and "--sandbox" in plain


def test_prompt_names_image_generator_subagent_and_optional_ref_and_size() -> None:
    prompt = antigravity_images.build_prompt("a golden duck", image="/tmp/ref.png", size="16:9")
    assert 'TypeName="image-generator"' in prompt
    assert "Reference image to edit or start from: /tmp/ref.png" in prompt
    assert "Requested size or aspect ratio: 16:9" in prompt
    assert prompt.endswith("Picture request:\na golden duck")


def test_acp_turn_passes_no_mcp_servers_and_copies_generated_picture(tmp_path: Path, monkeypatch) -> None:
    _fake_cli(monkeypatch)
    brain = tmp_path / "brain"
    monkeypatch.setenv("DUCKY_AGY_BRAIN_DIR", str(brain))

    # Earlier picture and internal/uploaded files must be ignored.
    sess_dir = brain / "sess-1"
    (sess_dir / ".system_generated").mkdir(parents=True)
    (sess_dir / ".user_uploaded").mkdir(parents=True)
    old = sess_dir / "old.png"
    old.write_bytes(b"old")
    os.utime(old, (time.time() - 120, time.time() - 120))
    (sess_dir / ".system_generated" / "internal.png").write_bytes(b"internal")
    (sess_dir / ".user_uploaded" / "upload.png").write_bytes(b"upload")

    seen: dict[str, Any] = {"requests": [], "closed": False}

    class FakeClient:
        stderr_tail = ""

        def __init__(self, *, argv, cwd, notification_handler, request_handler):
            seen["argv"] = argv
            seen["cwd"] = cwd
            self._notify = notification_handler
            self._req = request_handler

        def request(self, method: str, params: dict[str, Any], **_kw) -> dict[str, Any]:
            seen["requests"].append((method, params))
            if method == "initialize":
                return {"protocolVersion": 1}
            if method == "session/new":
                return {"sessionId": "sess-1"}
            if method == "session/prompt":
                made = sess_dir / "rubber_duck.jpg"
                made.write_bytes(b"jpg-bytes")
                self._notify(
                    "session/update",
                    {
                        "sessionId": "sess-1",
                        "update": {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": str(made)},
                        },
                    },
                )
                return {"stopReason": "end_turn"}
            return {}

        def close(self) -> None:
            seen["closed"] = True

    monkeypatch.setattr(antigravity_images, "JsonRpcStdioClient", FakeClient)
    out_dir = tmp_path / "out"
    raw = antigravity_images.antigravity_image("a duck", size="1024x1024", output_dir=str(out_dir))
    data = json.loads(raw)
    assert data["ok"] is True
    assert data["model"] == "antigravity image-generator"
    dest = Path(data["downloaded"][0])
    assert dest.parent == out_dir and dest.suffix == ".jpg" and dest.read_bytes() == b"jpg-bytes"
    assert seen["closed"] is True
    # Zero MCP servers: Antigravity cannot call ducky_generate_image back.
    session_new = dict(seen["requests"])["session/new"]
    assert session_new["mcpServers"] == []
    prompt_text = dict(seen["requests"])["session/prompt"]["prompt"][0]["text"]
    assert "a duck" in prompt_text and "1024x1024" in prompt_text


def test_reference_image_is_never_mistaken_for_output_and_text_path_fallback_works(tmp_path: Path, monkeypatch) -> None:
    _fake_cli(monkeypatch)
    brain = tmp_path / "brain"
    monkeypatch.setenv("DUCKY_AGY_BRAIN_DIR", str(brain))
    ref = brain / "sess-edit" / "input.png"
    ref.parent.mkdir(parents=True)
    ref.write_bytes(b"ref-bytes")

    other = tmp_path / "alt_location" / "edited.webp"
    other.parent.mkdir(parents=True)

    def fake_turn(**_kw):
        other.write_bytes(b"edited-webp")
        return "sess-edit", f"Saved at {other}", "", ""

    monkeypatch.setattr(antigravity_images, "_run_acp_image_turn", fake_turn)
    data = json.loads(
        antigravity_images.antigravity_image("add a red hat", image=str(ref), output_dir=str(tmp_path / "out"))
    )
    dest = Path(data["downloaded"][0])
    assert dest.suffix == ".webp" and dest.read_bytes() == b"edited-webp"


def test_direct_call_returns_model_picture_and_persists_for_chat(tmp_path: Path, monkeypatch) -> None:
    _fake_cli(monkeypatch)
    brain = tmp_path / "brain"
    monkeypatch.setenv("DUCKY_AGY_BRAIN_DIR", str(brain))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))

    def fake_turn(**_kw):
        p = brain / "sess-direct" / "pic.png"
        p.parent.mkdir(parents=True)
        p.write_bytes(b"png-direct")
        return "sess-direct", str(p), "", ""

    monkeypatch.setattr(antigravity_images, "_run_acp_image_turn", fake_turn)

    persisted: list[dict[str, Any]] = []
    saved_file = tmp_path / "kept.png"

    fake_gen = types.SimpleNamespace(
        _chat_of_caller=lambda: "chat-42",
        save_generated_image=lambda raw, **kw: (
            saved_file.write_bytes(raw),
            persisted.append(kw),
            {"path": str(saved_file), "media_url": "http://127.0.0.1:4200/generated-images/kept.png"},
        )[-1],
    )
    fake_api = types.ModuleType("backend.plugin_api")
    fake_api.model_picture = lambda p: ("IMG", p)
    fake_api.generated_images = fake_gen
    monkeypatch.setitem(sys.modules, "backend.plugin_api", fake_api)

    result = antigravity_images.antigravity_image("a duck")
    assert isinstance(result, list) and len(result) == 2
    meta = json.loads(result[0])
    assert meta["ok"] is True and meta["media_url"].endswith("/kept.png")
    assert result[1] == ("IMG", str(saved_file))
    assert persisted and persisted[0]["conv_id"] == "chat-42" and persisted[0]["gateway"] == "antigravity_image"


def test_validation_signed_out_quota_timeout_and_empty_turn_errors(tmp_path: Path, monkeypatch) -> None:
    assert antigravity_images.antigravity_image("") == "Error: prompt is empty"
    assert "longer than" in antigravity_images.antigravity_image("x" * 5000)
    assert "not found" in antigravity_images.antigravity_image("a duck", image=str(tmp_path / "missing.png"))

    _fake_cli(monkeypatch, binary="")
    assert "Antigravity CLI not found" in antigravity_images.antigravity_image("a duck")

    _fake_cli(monkeypatch, logged_in=False)
    assert "signed out" in antigravity_images.antigravity_image("a duck")

    _fake_cli(monkeypatch, logged_in=True)
    monkeypatch.setenv("DUCKY_AGY_BRAIN_DIR", str(tmp_path / "empty-brain"))

    monkeypatch.setattr(antigravity_images, "_run_acp_image_turn", lambda **_kw: (_ for _ in ()).throw(AcpTimeout("t")))
    assert "made no picture in 10 minutes" in antigravity_images.antigravity_image("a duck")

    forgot = []
    monkeypatch.setattr(agy_cli, "forget_models", lambda: forgot.append(True))
    monkeypatch.setattr(
        antigravity_images,
        "_run_acp_image_turn",
        lambda **_kw: (_ for _ in ()).throw(AcpError("Authentication required: please sign in")),
    )
    assert "signed out" in antigravity_images.antigravity_image("a duck")
    assert forgot == [True]

    monkeypatch.setattr(
        antigravity_images,
        "_run_acp_image_turn",
        lambda **_kw: ("sess-quota", "Failed: image-generator quota exhausted (RESOURCE_EXHAUSTED)", "", ""),
    )
    err = antigravity_images.antigravity_image("a duck")
    assert err == "Error: Antigravity finished without a picture; it said: Failed: image-generator quota exhausted (RESOURCE_EXHAUSTED)"

    monkeypatch.setattr(antigravity_images, "_run_acp_image_turn", lambda **_kw: ("sess-empty", "", "", ""))
    assert antigravity_images.antigravity_image("a duck") == "Error: Antigravity finished without a picture"


def test_is_visible_respects_install_and_signed_out_state(tmp_path: Path, monkeypatch) -> None:
    fake_bin = tmp_path / "agy.exe"
    monkeypatch.setattr(agy_cli, "managed_bin", lambda: fake_bin)
    monkeypatch.setattr(antigravity_images.shutil, "which", lambda _n: None)
    monkeypatch.setitem(agy_cli._models, "bin", "")
    monkeypatch.setitem(agy_cli._models, "signed_in", None)

    assert antigravity_images.is_visible() is False

    fake_bin.write_bytes(b"exe")
    assert antigravity_images.is_visible() is True

    monkeypatch.setitem(agy_cli._models, "bin", str(fake_bin))
    monkeypatch.setitem(agy_cli._models, "signed_in", False)
    assert antigravity_images.is_visible() is False

    # After forget_models() (e.g. just signed in), bin resets to "" so it becomes visible again.
    agy_cli.forget_models()
    assert antigravity_images.is_visible() is True


def test_pictures_antigravity_saved_during_chat_turn_go_to_the_chat(tmp_path: Path, monkeypatch) -> None:
    kept: list[tuple[str, str, str]] = []
    fake = types.ModuleType("frontend.ui_web.generated_images")
    fake.note_image_file = lambda path, conv_id, gateway: kept.append((Path(path).name, conv_id, gateway)) or {"ok": True}
    monkeypatch.setitem(sys.modules, "frontend.ui_web.generated_images", fake)

    folder = tmp_path / "sess-chat"
    folder.mkdir(parents=True)
    old = folder / "earlier.png"
    old.write_bytes(b"png")
    started = time.time()
    os.utime(old, (started - 60, started - 60))
    (folder / "fresh.jpg").write_bytes(b"jpg")
    (folder / "notes.txt").write_text("not a picture", encoding="utf-8")
    (folder / ".user_uploaded").mkdir()
    (folder / ".user_uploaded" / "ref.png").write_bytes(b"ref")

    assert antigravity_adapter._keep_antigravity_pictures(tmp_path, "sess-chat", "chat-1", started) == 1
    assert kept == [("fresh.jpg", "chat-1", "antigravity")]
    assert antigravity_adapter._keep_antigravity_pictures(tmp_path, "", "chat-1", started) == 0
    assert antigravity_adapter._keep_antigravity_pictures(tmp_path, "sess-other", "chat-1", started) == 0
