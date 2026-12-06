from __future__ import annotations

import io
import json
import os
import subprocess
from typing import Any

from backend import agy_cli
from backend import antigravity_adapter as aga
from backend.test_registration import _registered


def test_registered_with_a_code_box_login_under_google() -> None:
    agent = _registered().coding_agents["antigravity"]
    for hook in ("login", "login_submit", "login_status", "login_cancel", "logout", "is_limit_error",
                 "account_env", "account_browser_login", "account_status", "account_logout", "account_usage"):
        assert callable(agent[hook]), hook
    assert agent["settings_defaults"]["auto_approve"] is True
    assert isinstance(agent["factory"](), aga.AntigravityAdapter)


def test_plugin_json_lists_the_agent() -> None:
    from pathlib import Path

    manifest = json.loads((Path(__file__).parent.parent / "plugin.json").read_text(encoding="utf-8"))
    assert "antigravity" in [a["id"] for a in manifest["contributes"]["llm.coding_agents"]]


def _up(i: int, state: str, kind: str, **kw: Any) -> dict[str, Any]:
    return {"event": "step_update", "step_update": {"conversation_id": "conv-9", "step_index": i,
                                                    "state": state, "step_type": kind, **kw}}


def test_stream_as_agy_prints_it() -> None:
    """Lines as `agy -p … --output-format stream-json` prints them: matches Ducky's
    Claude Code / Codex 1:1 event & persisted block contract."""
    events: list[dict[str, Any]] = []
    s = aga.AgyStream("c1", "r1", events.append)
    tool = {
        "name": "call_mcp_tool",
        "parameters": {"ServerName": "uefn", "ToolName": "workspace_find", "Arguments": {"pattern": "*.verse"}},
    }
    for line in [
        {"event": "init", "conversation_id": "conv-9", "init": {"model": "gemini-4-neon-low"}},
        _up(0, "DONE", "user_input"),
        _up(1, "DONE", "system_message"),
        _up(2, "DONE", "agent_response", usage={"input_tokens": 90, "cache_read_tokens": 30}),
        _up(3, "ACTIVE", "tool", tool_name="call_mcp_tool", tool_info=tool),
        _up(3, "DONE", "tool", tool_name="call_mcp_tool", tool_info={**tool, "output": "a.verse"}),
        _up(3, "DONE", "tool", tool_name="call_mcp_tool", tool_info={**tool, "output": "again"}),
        _up(4, "ACTIVE", "agent_response", text_delta="Found"),
        _up(4, "DONE", "agent_response", text_delta=" it.\n"),
        {"event": "result", "result": {"conversation_id": "conv-9", "status": "SUCCESS", "response": "Found it.\n",
                                       "usage": {"input_tokens": 120, "output_tokens": 8, "cache_read_tokens": 40}}},
    ]:
        s.on_line(json.dumps(line))
    s.on_line("not json")
    blocks = s.finalize_blocks()
    kinds = [e["type"] for e in events]
    assert kinds[0] == "status" and kinds[-1] == "status"
    assert [k for k in kinds if k in ("tool", "tool_done")] == ["tool", "tool_done"]  # repeated done & system_message ignored
    assert "".join(e["text"] for e in events if e["type"] == "text_delta") == "Found it.\n"
    tool_open, tool_close = events[1], events[2]
    assert tool_open["tool"] == {"name": "workspace_find", "arguments": {"pattern": "*.verse"}, "status": "pending"}
    assert tool_close["success"] is True
    assert tool_close["tool"]["name"] == "workspace_find"
    assert tool_close["tool"]["arguments"] == {"pattern": "*.verse"}
    assert tool_close["tool"]["result"] == "a.verse"
    assert tool_close["tool"]["status"] == "success"
    assert tool_close["tool"]["durationMs"] >= 1
    assert all(e["conv_id"] == "c1" and e["run_id"] == "r1" for e in events)
    assert len(blocks) == 1 and blocks[0]["type"] == "tool_call"
    assert blocks[0]["name"] == "workspace_find"
    assert blocks[0]["arguments"] == {"pattern": "*.verse"}
    assert blocks[0]["duration_ms"] >= 1
    assert blocks[0]["result"] == {"ok": True, "data": "a.verse", "hint": ""}
    assert blocks[0]["status"] == "success"
    assert s.trailing_text() == "Found it."
    assert "".join(s.text_parts) == "Found it.\n" and s.session_id == "conv-9"
    assert s.usage["input_tokens"] == 120 and s.usage["output_tokens"] == 8 and s.usage["cache_read_tokens"] == 40
    assert s.usage["context_tokens"] == 120 and s.usage["model"] == "gemini-4-neon-low"
    assert s.usage["context_limit"] == 1_000_000
    assert s.error_text == ""


def test_interleaved_thinking_text_and_tools_break_out_and_skip_system_messages() -> None:
    events: list[dict[str, Any]] = []
    s = aga.AgyStream("c2", "r2", events.append)
    for line in [
        _up(0, "DONE", "system_message"),
        _up(1, "DONE", "checkpoint"),
        _up(2, "ACTIVE", "agent_thought", thinking_delta="Checking files first."),
        _up(3, "ACTIVE", "agent_response", text_delta="Let me inspect Content/Verse."),
        _up(4, "ACTIVE", "tool", tool_name="workspace_list_dir", tool_info={"parameters": {"path": "Content/Verse"}}),
        _up(4, "DONE", "tool", tool_name="workspace_list_dir", tool_info={"output": "Doors/\nXP/"}),
        _up(5, "ACTIVE", "agent_response", text_delta="Now reading walkup_door.verse."),
        _up(6, "ACTIVE", "tool", tool_name="workspace_read_file", tool_info={"parameters": {"path": "Doors/walkup_door.verse"}}),
        _up(6, "DONE", "tool", tool_name="workspace_read_file", tool_info={"output": "using { /Fortnite.com }"}),
        _up(7, "ACTIVE", "agent_response", text_delta="All clear!"),
    ]:
        s.on_line(json.dumps(line))
    blocks = s.finalize_blocks()
    assert [b["type"] for b in blocks] == ["thinking", "text", "tool_call", "text", "tool_call"]
    assert blocks[0]["text"] == "Checking files first."
    assert blocks[1]["text"] == "Let me inspect Content/Verse."
    assert blocks[2]["name"] == "workspace_list_dir" and blocks[2]["arguments"] == {"path": "Content/Verse"}
    assert blocks[3]["text"] == "Now reading walkup_door.verse."
    assert blocks[4]["name"] == "workspace_read_file"
    assert s.trailing_text() == "All clear!"
    assert not any(e.get("tool", {}).get("name") in ("system_message", "checkpoint") for e in events)


def test_parallel_tools_pair_positionally_and_merge_late_mcp_args() -> None:
    events: list[dict[str, Any]] = []
    s = aga.AgyStream("c3", "r3", events.append)
    for line in [
        _up(1, "ACTIVE", "tool", tool_name="call_mcp_tool", tool_info={}),
        _up(2, "ACTIVE", "tool", tool_name="workspace_list_dir", tool_info={"parameters": {"path": "Content"}}),
        # Second tool finishes first: must wait until first tool's chip closes.
        _up(2, "DONE", "tool", tool_name="workspace_list_dir", tool_info={"output": "Verse/"}),
        _up(1, "DONE", "tool", tool_name="call_mcp_tool", tool_info={
            "parameters": {"ServerName": "uefn", "ToolName": "ducky_get_status", "Arguments": {}},
            "output": {"content": [{"type": "text", "text": "online"}]},
        }),
    ]:
        s.on_line(json.dumps(line))
    tool_events = [(e["type"], e["tool"]["name"]) for e in events if e["type"] in ("tool", "tool_done")]
    assert tool_events == [
        ("tool", "call_mcp_tool"),
        ("tool_done", "ducky_get_status"),
        ("tool", "workspace_list_dir"),
        ("tool_done", "workspace_list_dir"),
    ]
    blocks = s.finalize_blocks()
    assert [(b["name"], b["result"]["data"]) for b in blocks] == [
        ("ducky_get_status", "online"),
        ("workspace_list_dir", "Verse/"),
    ]


def test_internal_focus_and_steps_emit_status_not_tool_cards() -> None:
    events: list[dict[str, Any]] = []
    s = aga.AgyStream("c4", "r4", events.append)
    for line in [
        _up(1, "ACTIVE", "tool", tool_name="update_focus", tool_info={"parameters": {"focus": "Inspecting Verse files"}}),
        _up(1, "DONE", "tool", tool_name="update_focus", tool_info={"output": "OK"}),
        _up(2, "DONE", "tool", tool_name="update_steps", tool_info={"parameters": {"steps": [
            {"title": "Read files", "status": "done"},
            {"title": "Fix bug", "status": "in_progress"},
        ]}}),
    ]:
        s.on_line(json.dumps(line))
    assert [e for e in events if e["type"] in ("tool", "tool_done")] == []
    assert [e["text"] for e in events if e["type"] == "status"] == [
        "Inspecting Verse files",
        "Plan 1/2 · Fix bug",
    ]
    assert s.finalize_blocks() == []


def test_result_text_used_when_nothing_streamed_and_errors_kept() -> None:
    s = aga.AgyStream("c", "r", lambda e: None)
    s.on_line(json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": "Hi.\n"}}))
    assert s.text_parts == ["Hi."]
    s.on_line(json.dumps({"event": "error", "error": {"message": "boom"}}))
    assert s.error_text == "boom"
    s.on_line(json.dumps({"event": "result", "result": {"status": "FAILED", "error": "quota exceeded"}}))
    assert s.error_text == "quota exceeded"

def test_argv() -> None:
    argv = aga.build_argv(binary="agy", prompt="hi", model="gemini-3-pro", extra_args="--foo 1",
                          auto_approve=True, add_dir="D", session_id="conv-9")
    assert argv[:5] == ["agy", "-p", "hi", "--output-format", "stream-json"]
    assert argv[argv.index("--model") + 1] == "gemini-3-pro"
    assert argv[argv.index("--conversation") + 1] == "conv-9"
    assert "--dangerously-skip-permissions" in argv and argv[-2:] == ["--foo", "1"]
    plain = aga.build_argv(binary="agy", prompt="hi", model="auto", extra_args="", auto_approve=False)
    assert "--model" not in plain and "--conversation" not in plain and "--dangerously-skip-permissions" not in plain


def test_system_prompt_and_long_message_go_in_files(tmp_path) -> None:
    text = aga.build_prompt(tmp_path, "Be Ducky.", "x" * (aga.ARG_PROMPT_MAX + 1), resumed=False)
    assert (tmp_path / "instructions.md").read_text(encoding="utf-8") == "Be Ducky."
    assert (tmp_path / "message.md").is_file() and len(text) < 1000
    assert aga.build_prompt(tmp_path, "Be Ducky.", "hi", resumed=True) == "hi"


def test_mcp_merge_keeps_other_servers_and_no_chat_identity(tmp_path) -> None:
    host = tmp_path / "host.json"
    bridge = ["node", "bridge.js", "--ducky-run-id", "run-1"]
    host.write_text(json.dumps({"mcpServers": {"uefn": {
        "command": "node", "args": ["bridge.js", "--ducky-run-id", "run-1", "--x"],
        "env": {"DUCKY_CONV_ID": "c1", "DUCKY_BRIDGE_ARGV": json.dumps(bridge), "PATH_EXTRA": "p"}}}}))
    target = tmp_path / "agy" / "mcp_config.json"
    target.parent.mkdir()
    target.write_text(json.dumps({"mcpServers": {"mine": {"command": "x"}}}))

    env = aga.merge_mcp(str(host), target)

    saved = json.loads(target.read_text(encoding="utf-8"))["mcpServers"]
    assert saved["mine"] == {"command": "x"}
    assert saved["uefn"]["args"] == ["bridge.js", "--x"]
    assert "DUCKY_CONV_ID" not in saved["uefn"]["env"] and saved["uefn"]["env"]["PATH_EXTRA"] == "p"
    assert json.loads(saved["uefn"]["env"]["DUCKY_BRIDGE_ARGV"]) == ["node", "bridge.js"]
    assert env["DUCKY_CONV_ID"] == "c1"  # the chat's identity rides the agy process instead
    before = target.stat().st_mtime_ns
    aga.merge_mcp(str(host), target)  # the same server again: the file is left alone
    assert target.stat().st_mtime_ns == before


def test_models_and_sign_in_state() -> None:
    rows = agy_cli.parse_models("Available models:\n  gemini-3-pro   Gemini 3 Pro\n- claude-sonnet-4-5 (Claude)\nauto\n")
    assert [r["id"] for r in rows] == ["gemini-3-pro", "claude-sonnet-4-5"]
    assert rows[0]["name"] == "Gemini 3 Pro"

    def fake(out: str, rc: int = 0):
        return lambda *a, **k: subprocess.CompletedProcess(a, rc, out, "")

    agy_cli.forget_models()
    assert agy_cli.account_models("agy", run=fake("Please sign in to use Antigravity.", 1), force=True) == (False, [])
    state, got = agy_cli.account_models("agy", run=fake("gemini-3-pro Gemini 3 Pro"), force=True)
    assert state is True and got[0]["id"] == "gemini-3-pro"
    agy_cli.forget_models()


class _FakeLogin:
    def __init__(self, lines: list[str], exit_after_code: int | None = 0, says: str = "") -> None:
        self.stdout = iter(lines)
        self.stdin = io.StringIO()
        self._rc: int | None = None
        self._exit = exit_after_code
        self._says = says

    def poll(self) -> int | None:
        if self._rc is None and self.stdin.getvalue():
            if self._says:
                agy_cli._login["out"].append(self._says)
            self._rc = self._exit
        return self._rc

    def kill(self) -> None:
        self._rc = -9


def test_login_opens_the_default_browser_and_takes_the_code(monkeypatch) -> None:
    monkeypatch.setattr(agy_cli, "resolve_bin", lambda override="": "agy")
    url = "https://accounts.google.com/o/oauth2/auth?client_id=x&state=y"
    proc = _FakeLogin(["Starting...\n", f"Open this link: {url}\n"])
    opened: list[str] = []

    out = agy_cli.start_login(popen=lambda *a, **k: proc, open_url=opened.append, wait_s=5)

    assert out["login_ui"] == "code_modal" and out["auth_url"] == url and opened == [url]
    assert agy_cli.login_status()["session_alive"] is True
    done = agy_cli.submit_code(" 4/0Abc-code ", wait_s=2)
    assert done["logged_in"] is True and proc.stdin.getvalue() == "4/0Abc-code\n"
    assert agy_cli.login_status()["logged_in"] is False  # nothing pending any more


def test_a_refused_code_says_why(monkeypatch) -> None:
    monkeypatch.setattr(agy_cli, "resolve_bin", lambda override="": "agy")
    proc = _FakeLogin(["https://accounts.google.com/x\n"], exit_after_code=1, says="invalid_grant: Bad Request\n")
    agy_cli.start_login(popen=lambda *a, **k: proc, open_url=lambda u: None, wait_s=5)
    out = agy_cli.submit_code("bad", wait_s=2)
    assert out["ok"] is False and "invalid_grant" in out["error"]
    assert agy_cli.submit_code("again")["error"].startswith("This sign-in ended")


def test_the_tables_log_in_opens_the_browser_and_the_plugins_code_box(monkeypatch) -> None:
    """Old: a terminal tab waiting for the code, no box. Now Google opens in the browser and
    ui/agy_login.js shows the box while popup_state says open."""
    monkeypatch.setattr(agy_cli, "resolve_bin", lambda override="": "agy.exe")
    proc = _FakeLogin(["https://accounts.google.com/o/oauth2/auth?x=1\n"])
    opened: list[str] = []
    real = agy_cli.start_login
    monkeypatch.setattr(agy_cli, "start_login", lambda cli_path="": real(
        cli_path, popen=lambda *a, **k: proc, open_url=opened.append, wait_s=5))
    assert agy_cli.popup_state()["open"] is False

    assert "message" in aga.account_browser_login("C:/acc")
    assert opened == ["https://accounts.google.com/o/oauth2/auth?x=1"]
    assert agy_cli.popup_state() == {"ok": True, "open": True, "auth_url": opened[0]}
    assert aga.account_status(None) == {"loggedIn": False, "pending": True}  # the table spins

    assert aga.popup_submit("4/0code")["logged_in"] is True
    assert agy_cli.popup_state()["open"] is False


def test_the_rows_code_box_never_also_pops_the_plugins_box(monkeypatch) -> None:
    monkeypatch.setattr(agy_cli, "resolve_bin", lambda override="": "agy.exe")
    proc = _FakeLogin(["https://accounts.google.com/x\n"])
    agy_cli.start_login(popen=lambda *a, **k: proc, open_url=lambda u: None, wait_s=5)
    assert agy_cli.popup_state()["open"] is False
    agy_cli.cancel_login()


def test_a_failed_start_tells_the_table(monkeypatch) -> None:
    monkeypatch.setattr(agy_cli, "start_login", lambda cli_path="": {"ok": False, "error": "downloading"})
    assert aga.account_browser_login(None) == {"error": "downloading"}
    assert aga.account_env("C:/acc") == {}
    monkeypatch.setattr(agy_cli, "account_models", lambda b, **k: (False, []))
    assert aga.account_status(None) == {"loggedIn": False}
    monkeypatch.setattr(agy_cli, "account_models", lambda b, **k: (True, []))
    assert aga.account_status("C:/acc") == {"loggedIn": True}
    monkeypatch.setattr(agy_cli, "resolve_bin", lambda override="": "")
    assert aga.account_status(None)["loggedIn"] is False


def test_a_sign_in_made_elsewhere_reaches_the_model_picker_on_refresh(monkeypatch) -> None:
    """Signed in in a terminal: the picker kept a signed-out list (no models) for 20 minutes."""
    monkeypatch.setattr(agy_cli, "resolve_bin", lambda override="": "agy.exe")
    refreshed: list[int] = []
    monkeypatch.setattr(agy_cli, "refresh_agents", lambda: refreshed.append(1))
    agy_cli._models.update(bin="agy.exe", signed_in=False, at=1e18)  # cached: signed out
    answers = iter([(True, [{"id": "gemini-4-neon-low"}]), (True, [])])
    monkeypatch.setattr(agy_cli, "account_models", lambda b, force=False, **k: (
        agy_cli._models.update(signed_in=(st := next(answers))[0]) or st))
    assert aga.account_status(None) == {"loggedIn": True} and refreshed == [1]
    assert aga.account_status(None) == {"loggedIn": True} and refreshed == [1]  # no change: no re-read
    agy_cli.forget_models()


def test_only_googles_signed_agy_runs_never_a_shim(monkeypatch, tmp_path) -> None:
    """A Google AI plan is only allowed through Antigravity itself: a look-alike `agy` on PATH
    (a shim that talks to Google with the person's sign-in) gets their account banned."""
    shim, real = tmp_path / "agy.cmd", tmp_path / "agy.exe"
    shim.write_text("@echo off")
    real.write_bytes(b"MZ")
    try:
        from backend.plugin_api import base
    except ImportError:  # app older than backend.plugin_api
        from backend.agent.coding_agents import base

    monkeypatch.setattr(base, "which_cli", lambda name, override="": str(shim))
    monkeypatch.setattr(agy_cli, "managed_bin", lambda: real)
    monkeypatch.setattr(agy_cli, "google_signed", lambda p: p == str(real))
    assert agy_cli.resolve_bin() == str(real)
    monkeypatch.setattr(agy_cli, "google_signed", lambda p: False)
    assert agy_cli.resolve_bin() == ""  # nothing Google-signed: nothing runs


def test_google_signed_reads_the_signer_once(monkeypatch, tmp_path) -> None:
    import pytest

    if os.name != "nt":
        pytest.skip("Authenticode is Windows only")
    exe = tmp_path / "agy.exe"
    exe.write_bytes(b"MZ")
    calls: list[str] = []

    def run(argv, **kw):
        calls.append(kw["env"]["DUCKY_AGY_PATH"])
        return subprocess.CompletedProcess(argv, 0, "google\n" if "good" in str(exe) else "", "")

    monkeypatch.setattr(agy_cli, "hidden", lambda: {})
    agy_cli._signed.clear()
    assert agy_cli.google_signed(str(exe), run=run) is False and agy_cli.google_signed(str(exe), run=run) is False
    assert calls == [str(exe)]  # cached per file version
    exe = tmp_path / "good.exe"
    exe.write_bytes(b"MZ")
    assert agy_cli.google_signed(str(exe), run=run) is True
    assert agy_cli.google_signed(str(tmp_path / "missing.exe"), run=run) is False
    agy_cli._signed.clear()


def test_the_real_install_is_google_signed() -> None:
    """On a PC with Ducky's Antigravity installed: Google's build passes the check."""
    import pytest

    if os.name != "nt" or not agy_cli.managed_bin().is_file():
        pytest.skip("no Antigravity install here")
    assert agy_cli.google_signed(str(agy_cli.managed_bin())) is True


def test_google_signed_uses_system_powershell_and_retries_a_failed_probe(monkeypatch, tmp_path) -> None:
    import pytest

    if os.name != "nt":
        pytest.skip("Authenticode is Windows only")

    exe = tmp_path / "agy.exe"
    exe.write_bytes(b"MZ")
    system_root = tmp_path / "Windows"
    powershell = system_root / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    powershell.parent.mkdir(parents=True)
    powershell.touch()
    path = r"%SystemRoot%\System32\WindowsPowerShell\v1.0"
    module_path = str(tmp_path / "PowerShell 7" / "Modules")
    monkeypatch.setenv("SystemRoot", str(system_root))
    monkeypatch.setenv("PATH", path)
    monkeypatch.setenv("PSModulePath", module_path)
    monkeypatch.setattr(agy_cli, "_signed", {})
    monkeypatch.setattr(agy_cli, "hidden", lambda: {})

    results = iter([(1, "", "Module loading failed"), (0, "google\n", "")])

    def run(argv, **kwargs):
        assert argv[0] == str(powershell)
        env = kwargs["env"]
        assert env["DUCKY_AGY_PATH"] == str(exe)
        assert all(key.casefold() != "psmodulepath" for key in env)
        returncode, stdout, stderr = next(results)
        return subprocess.CompletedProcess(argv, returncode, stdout, stderr)

    assert agy_cli.google_signed(str(exe), run=run) is False
    assert agy_cli.google_signed(str(exe), run=run) is True
    assert agy_cli.google_signed(str(exe), run=run) is True
    assert os.environ["PATH"] == path
    assert os.environ["PSModulePath"] == module_path


def _as_mac(monkeypatch, machine: str = "arm64") -> None:
    """sys.platform only: patching os.name too breaks pathlib on the Windows test host."""
    import platform
    import sys

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: machine)


def test_darwin_targets_and_codesign_check(monkeypatch, tmp_path) -> None:
    """macOS: Google's darwin build per chip, and only a binary Google's Apple team signed runs."""
    exe = tmp_path / "agy"
    exe.write_bytes(b"\xcf\xfa\xed\xfe")
    monkeypatch.setattr(agy_cli, "_signed", {})
    _as_mac(monkeypatch)
    monkeypatch.setattr(agy_cli.os, "name", "posix")  # no Path is made until undo below
    assert agy_cli.platform_target() == "darwin_arm64"
    _as_mac(monkeypatch, "x86_64")
    assert agy_cli.platform_target() == "darwin_amd64"
    team = {"id": "EQHXZ8M8AV"}

    def run(argv, **kw):
        assert argv[0] == "/usr/bin/codesign"
        return subprocess.CompletedProcess(argv, 0, "", f"Identifier=agy\nTeamIdentifier={team['id']}\n")

    assert agy_cli.google_signed(str(exe), run=run) is True
    agy_cli._signed.clear()
    team["id"] = "ABCDE12345"  # someone else's signature: refused
    assert agy_cli.google_signed(str(exe), run=run) is False


def test_darwin_install_unpacks_the_tarball(monkeypatch, tmp_path) -> None:
    import hashlib
    import tarfile

    _as_mac(monkeypatch)
    monkeypatch.setattr(agy_cli.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr("backend.cli_update.install_skip_reason", lambda: "")
    monkeypatch.setattr(agy_cli, "refresh_agents", lambda: None)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        info = tarfile.TarInfo("antigravity-cli/agy")
        info.size = 4
        tar.addfile(info, io.BytesIO(b"MACH"))
    blob = buf.getvalue()
    url = agy_cli._DOWNLOAD_PREFIX + "1.0/agy-darwin-arm64.tar.gz"
    feed = json.dumps({"version": "1.0", "url": url, "sha512": hashlib.sha512(blob).hexdigest()}).encode()
    monkeypatch.setattr(agy_cli.urllib.request, "urlopen", lambda u, timeout=0: io.BytesIO(blob))
    out = agy_cli.install(fetch=lambda u: feed)
    assert out["ok"] is True, out
    assert agy_cli.managed_bin().read_bytes() == b"MACH"  # agy on a Mac; agy.exe on this test host


def test_limit_errors() -> None:
    assert aga.is_limit_error("RESOURCE_EXHAUSTED: 429") and not aga.is_limit_error("syntax error")


# A fake `agy acp`: speaks ACP JSON-RPC over stdio with payloads shaped like the real agy 1.5.25
# (Dec 2026 probe: tool_call carries name + args + rawInput; prompt result carries usage).
_FAKE_ACP = r'''
import json, sys
log, hangs_file = sys.argv[1], sys.argv[2]
def send(m): print(json.dumps(m), flush=True)
def up(sid, u): send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": u}})
for raw in sys.stdin:
    m = json.loads(raw)
    with open(log, "a", encoding="utf-8") as f:
        f.write(json.dumps(m) + "\n")
    meth, rid = m.get("method"), m.get("id")
    p = m.get("params") or {}
    if meth == "initialize":
        send({"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": 1}})
    elif meth == "session/new":
        send({"jsonrpc": "2.0", "id": rid, "result": {"sessionId": "s-new"}})
    elif meth in ("session/resume", "session/set_model", "session/set_config_option"):
        send({"jsonrpc": "2.0", "id": rid, "result": {}})
    elif meth == "session/prompt":
        sid = p["sessionId"]
        hangs = int(open(hangs_file).read())
        if hangs > 0:
            open(hangs_file, "w").write(str(hangs - 1))
            for nested in sys.stdin:
                with open(log, "a", encoding="utf-8") as f:
                    f.write(nested)
                if json.loads(nested).get("method") == "session/cancel":
                    send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "cancelled"}})
                    break
            continue
        up(sid, {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": "Reading the file."}})
        args = {"AbsolutePath": "C:/p/Header.tsx", "StartLine": 1, "EndLine": 450}
        up(sid, {"sessionUpdate": "tool_call", "toolCallId": "t1", "name": "view_file", "args": args,
                 "rawInput": args, "status": "in_progress", "kind": "read"})
        up(sid, {"sessionUpdate": "tool_call_update", "toolCallId": "t1", "name": "view_file", "args": args,
                 "status": "completed", "content": [{"type": "content", "content": {"type": "text", "text": "ok"}}]})
        up(sid, {"sessionUpdate": "usage_update", "used": 14368, "size": 1000000})
        up(sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "done"}})
        send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn",
              "usage": {"inputTokens": 5403, "outputTokens": 135, "cachedReadTokens": 8830}}})
'''


def _fake_agy(monkeypatch, tmp_path, hangs: int, idle_s: float = 5.0):
    """`agy acp` that goes silent ``hangs`` times (until cancelled), then answers. Returns a reader of
    the requests each run got, one list per run."""
    import functools
    import sys

    script = tmp_path / "fake_acp.py"
    script.write_text(_FAKE_ACP, encoding="utf-8")
    hangs_file = tmp_path / "hangs"
    hangs_file.write_text(str(hangs), encoding="utf-8")
    logs: list[Any] = []

    def argv(**kw: Any) -> list[str]:
        log = tmp_path / f"run{len(logs)}.ndjson"
        logs.append(log)
        return [sys.executable, str(script), str(log), str(hangs_file)]

    monkeypatch.setattr(aga, "build_acp_argv", argv)
    monkeypatch.setattr(aga, "watch_stall", functools.partial(aga.watch_stall, idle_s=idle_s, poll=0.02))
    monkeypatch.setattr(agy_cli, "resolve_bin", lambda override="": "agy")
    monkeypatch.setattr(aga, "prompt_dir", lambda conv_id: tmp_path)

    def runs() -> list[list[dict[str, Any]]]:
        return [[json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []
                for p in logs]
    return runs


def _req(run: list[dict[str, Any]], method: str) -> dict[str, Any]:
    return next(m for m in run if m.get("method") == method)


def _launch(**kw: Any):
    args = {"prompt": "fix the lag", "system_prompt": "sys", "cwd": ".", "conv_id": "chat1", "model": "",
            "mcp_config_path": "", "extra_args": "", "cli_path": "", "env": {}, "push": lambda e: None,
            "session_id": "c1", **kw}
    return aga.AntigravityAdapter().launch(**args)


def test_acp_turn_streams_thoughts_with_duration_and_full_tool_args(monkeypatch, tmp_path) -> None:
    runs = _fake_agy(monkeypatch, tmp_path, hangs=0)
    events: list[dict[str, Any]] = []
    result = _launch(session_id="", model="gemini-4-neon-low", env={"DUCKY_AGY_EFFORT": "high"},
                     push=events.append)
    assert result.ok and result.upstream_session_id == "s-new" and result.reply_text == "done"
    thinking, tool = result.blocks[0], result.blocks[1]
    assert thinking["type"] == "thinking" and thinking["text"] == "Reading the file."
    assert thinking["duration_ms"] >= 1
    assert tool["name"] == "Read"
    assert tool["arguments"]["file_path"] == "C:/p/Header.tsx"
    assert (tool["arguments"]["start_line"], tool["arguments"]["end_line"]) == (1, 450)
    assert any(e.get("type") == "thinking" or "thinking" in str(e.get("kind", "")) for e in events)
    assert result.usage["input_tokens"] == 5403 and result.usage["context_tokens"] == 14368
    assert result.usage["context_limit"] == 1000000
    run = runs()[0]
    assert _req(run, "session/set_model")["params"]["modelId"] == "gemini-4-neon-low"
    assert not [m for m in run if m.get("method") == "session/set_config_option"]  # -low already says it


def test_acp_session_gets_duckys_mcp_servers_with_this_chats_identity(monkeypatch, tmp_path) -> None:
    """agy acp ignores ~/.gemini/config/mcp_config.json: Ducky's servers ride in session/new."""
    host = tmp_path / "host_mcp.json"
    host.write_text(json.dumps({"mcpServers": {
        "uefn": {"command": "node", "args": ["bridge.mjs", "--x"], "env": {"DUCKY_CONV_ID": "chat1"}},
        "remote": {"url": "http://x"}}}), encoding="utf-8")
    assert aga.acp_mcp_servers(str(host)) == [{"name": "uefn", "command": "node", "args": ["bridge.mjs", "--x"],
                                               "env": [{"name": "DUCKY_CONV_ID", "value": "chat1"}]}]
    assert aga.acp_mcp_servers(str(tmp_path / "missing.json")) == []
    runs = _fake_agy(monkeypatch, tmp_path, hangs=0)
    assert _launch(session_id="", mcp_config_path=str(host)).ok
    assert _req(runs()[0], "session/new")["params"]["mcpServers"][0]["name"] == "uefn"


def test_acp_mcp_tool_names_are_unwrapped() -> None:
    # Live agy 1.5.25: Ducky tools arrive as mcp_uefn_<tool>, deferred ones via ducky_call_tool.
    assert aga._normalize_tool_name("mcp_uefn_workspace_edit_file") == "workspace_edit_file"
    assert aga._unwrap_tool_call("ducky_call_tool", {"name": "workspace_read_file",
                                                     "arguments": {"path": "a"}}) == ("workspace_read_file",
                                                                                      {"path": "a"})


def test_acp_effort_sets_thought_level_for_plain_models(monkeypatch, tmp_path) -> None:
    runs = _fake_agy(monkeypatch, tmp_path, hangs=0)
    assert _launch(session_id="", model="auto", env={"DUCKY_AGY_EFFORT": "xhigh"}).ok
    run = runs()[0]
    assert _req(run, "session/set_config_option")["params"] == {"sessionId": "s-new", "configId": "thought_level",
                                                                 "value": "xhigh"}
    assert not [m for m in run if m.get("method") == "session/set_model"]


def test_a_silent_agy_is_restarted_once_in_a_fresh_conversation(monkeypatch, tmp_path) -> None:
    runs = _fake_agy(monkeypatch, tmp_path, hangs=1, idle_s=0.3)
    result = _launch()
    first, second = runs()
    assert result.ok
    assert _req(first, "session/resume")["params"]["sessionId"] == "c1"
    assert _req(first, "session/cancel")["params"]["sessionId"] == "c1"
    assert not [m for m in second if m.get("method") == "session/resume"]
    prompt = _req(second, "session/prompt")["params"]["prompt"][0]["text"]
    assert 'ducky_read_chat(conv_id="chat1")' in prompt and "fix the lag" in prompt


def test_two_stalls_end_with_a_clear_error_never_a_third_run(monkeypatch, tmp_path) -> None:
    runs = _fake_agy(monkeypatch, tmp_path, hangs=2, idle_s=0.3)
    result = _launch()
    assert not result.ok and result.error == aga.STALLED and len(runs()) == 2


def test_the_persons_stop_is_never_retried(monkeypatch, tmp_path) -> None:
    import threading

    runs = _fake_agy(monkeypatch, tmp_path, hangs=1, idle_s=0.3)
    stop = threading.Event()
    stop.set()
    result = _launch(cancel=stop)
    assert len(runs()) == 1 and result.error != aga.STALLED


def test_a_running_tool_gets_the_longer_limit() -> None:
    import threading

    state = aga.AgyStream("chat1", "r", lambda e: None)
    state._open["1"] = "workspace_compile_verse"
    stop = threading.Event()
    stalled = aga.watch_stall(state, stop, None, idle_s=0.01, tool_idle_s=60, poll=0.01)
    assert not stop.wait(0.1) and not stalled.is_set()
    stop.set()


# Trimmed from a real `agy usage --json` (Dec 2026).
USAGE_JSON = {"status": "SUCCESS", "command": {"name": "usage", "data": {"groups": [
    {"name": "Gemini Models", "buckets": [
        {"id": "gemini-weekly", "window": "weekly", "remaining_fraction": 0.877, "reset_time": "2026-12-08T06:04:07Z"},
        {"id": "gemini-5h", "window": "5h", "remaining_fraction": 0.816, "reset_time": "2026-12-02T23:27:03Z"}]},
    {"name": "Claude and GPT models", "buckets": [
        {"id": "3p-5h", "window": "5h", "remaining_fraction": 1, "reset_time": "1970-01-01T00:00:00Z"}]}]}}}


def test_usage_bars_come_from_googles_own_cli(monkeypatch) -> None:
    """Bars come from Google's signed `agy usage --json`, never its tokens; asked once a minute."""
    import datetime as dt

    now = dt.datetime(2026, 12, 2, 21, 43, 3, tzinfo=dt.timezone.utc).timestamp()
    rows = agy_cli.parse_usage(USAGE_JSON, now=now)
    assert [(r["id"], r["label"], r["readout"]) for r in rows] == [
        ("gemini-weekly", "Gemini Models · Weekly", "12%"),
        ("gemini-5h", "Gemini Models · 5-hour limit", "18%"),
        ("3p-5h", "Claude and GPT models · 5-hour limit", "0%")]
    assert rows[1]["reset"] == "Resets in 1 hr 44 min" and rows[0]["reset"] == "Resets in 5d 8h"
    assert "reset" not in rows[2]  # 1970: nothing used yet
    assert agy_cli.parse_usage({"status": "ERROR"}) == []

    calls: list[list[str]] = []

    def run(argv, **_kw):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, json.dumps(USAGE_JSON), "")

    agy_cli._usage.update(at=0.0, bin="")
    assert len(agy_cli.account_usage("agy.exe", run=run)) == 3
    assert len(agy_cli.account_usage("agy.exe", run=run)) == 3
    assert calls == [["agy.exe", "usage", "--json"]]  # cached
    monkeypatch.setattr(agy_cli, "resolve_bin", lambda override="": "")  # no Google-signed agy: no bars
    assert aga.account_usage(None) == []
    agy_cli._usage.update(at=0.0, bin="")
