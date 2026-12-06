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


def _acp(s: aga.AgyStream, *updates: dict[str, Any], session: str = "s1") -> None:
    """Feed `agy acp` session/update notifications (shapes from a live agy 1.5.25 probe)."""
    for update in updates:
        s.on_notification("session/update", {"sessionId": session, "update": update})


def _thought(text: str) -> dict[str, Any]:
    return {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": text}}


def _msg(text: str) -> dict[str, Any]:
    return {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": text}}


def _call(tid: str, name: str, args: dict[str, Any] | None = None, status: str = "in_progress",
          **kw: Any) -> dict[str, Any]:
    update = {"sessionUpdate": "tool_call" if status == "in_progress" else "tool_call_update",
              "toolCallId": tid, "name": name, "status": status, **kw}
    if args is not None:
        update["args"] = update["rawInput"] = args
    return update


def _out(text: str) -> list[dict[str, Any]]:
    return [{"type": "content", "content": {"type": "text", "text": text}}]


def test_acp_stream_matches_duckys_event_and_block_contract() -> None:
    """Matches Ducky's Claude Code / Codex 1:1 live events and persisted blocks."""
    events: list[dict[str, Any]] = []
    s = aga.AgyStream("c1", "r1", events.append, model="gemini-4-neon-low")
    s.session_id = "s1"
    wrapped = {"ServerName": "uefn", "ToolName": "workspace_find", "Arguments": {"pattern": "*.verse"}}
    _acp(s,
         {"sessionUpdate": "available_commands_update", "availableCommands": []},
         {"sessionUpdate": "usage_update", "used": 120, "size": 1000000},
         _call("t1", "call_mcp_tool", wrapped),
         _call("t1", "call_mcp_tool", wrapped, status="completed", content=_out("a.verse")),
         _call("t1", "call_mcp_tool", wrapped, status="completed", content=_out("again")),
         _msg("Found"), _msg(" it.\n"))
    _acp(s, _msg("other chat"), session="s2")  # another session's update is never mixed in
    s.on_notification("session/other", {"sessionId": "s1"})
    s.ingest_acp_prompt_result({"stopReason": "end_turn",
                                "usage": {"inputTokens": 120, "outputTokens": 8, "cachedReadTokens": 40}})
    blocks = s.finalize_blocks()
    kinds = [e["type"] for e in events]
    assert [k for k in kinds if k in ("tool", "tool_done")] == ["tool", "tool_done"]  # repeated done ignored
    s.flush_stream()
    assert "".join(e["text"] for e in events if e["type"] == "text_delta") == "Found it.\n"
    tool_open, tool_close = events[0], events[1]
    assert tool_open["tool"] == {"name": "workspace_find", "arguments": {"pattern": "*.verse"}, "status": "pending"}
    assert tool_close["success"] is True and tool_close["tool"]["result"] == "a.verse"
    assert tool_close["tool"]["status"] == "success" and tool_close["tool"]["durationMs"] >= 1
    assert all(e["conv_id"] == "c1" and e["run_id"] == "r1" for e in events)
    assert len(blocks) == 1 and blocks[0]["name"] == "workspace_find"
    assert blocks[0]["arguments"] == {"pattern": "*.verse"}
    assert blocks[0]["result"] == {"ok": True, "data": "a.verse", "hint": ""} and blocks[0]["status"] == "success"
    assert s.trailing_text() == "Found it."
    assert s.usage["input_tokens"] == 120 and s.usage["output_tokens"] == 8 and s.usage["cache_read_tokens"] == 40
    assert s.usage["context_tokens"] == 120 and s.usage["model"] == "gemini-4-neon-low"
    assert s.usage["context_limit"] == 1_000_000


def test_interleaved_thinking_text_and_tools_break_out_with_thought_durations() -> None:
    s = aga.AgyStream("c2", "r2", lambda e: None)
    s.mark_turn_start()
    _acp(s,
         _thought("Checking files first."),
         _msg("Let me inspect Content/Verse."),
         _call("t1", "workspace_list_dir", {"path": "Content/Verse"}),
         _call("t1", "workspace_list_dir", status="completed", content=_out("Doors/\nXP/")),
         _thought("Now the door."),
         _msg("Now reading walkup_door.verse."),
         _call("t2", "mcp_uefn_workspace_read_file", {"path": "Doors/walkup_door.verse"}),
         _call("t2", "mcp_uefn_workspace_read_file", status="completed", content=_out("using { /Fortnite.com }")),
         _msg("All clear!"))
    blocks = s.finalize_blocks()
    assert [b["type"] for b in blocks] == ["thinking", "text", "tool_call", "thinking", "text", "tool_call"]
    assert blocks[0]["text"] == "Checking files first." and blocks[0]["duration_ms"] >= 1
    assert blocks[3]["text"] == "Now the door." and blocks[3]["duration_ms"] >= 1
    assert blocks[2]["name"] == "workspace_list_dir" and blocks[2]["arguments"] == {"path": "Content/Verse"}
    assert blocks[5]["name"] == "workspace_read_file"
    assert s.trailing_text() == "All clear!"


def test_parallel_tools_pair_positionally_and_merge_late_mcp_args() -> None:
    events: list[dict[str, Any]] = []
    s = aga.AgyStream("c3", "r3", events.append)
    _acp(s,
         _call("t1", "call_mcp_tool"),
         _call("t2", "workspace_list_dir", {"path": "Content"}),
         # Second tool finishes first: it must wait until the first tool's chip closes.
         _call("t2", "workspace_list_dir", status="completed", content=_out("Verse/")),
         _call("t1", "call_mcp_tool", {"ServerName": "uefn", "ToolName": "ducky_get_status", "Arguments": {}},
               status="completed", rawOutput={"content": [{"type": "text", "text": "online"}]}))
    tool_events = [(e["type"], e["tool"]["name"]) for e in events if e["type"] in ("tool", "tool_done")]
    assert tool_events == [("tool", "call_mcp_tool"), ("tool_done", "ducky_get_status"),
                           ("tool", "workspace_list_dir"), ("tool_done", "workspace_list_dir")]
    assert [(b["name"], b["result"]["data"]) for b in s.finalize_blocks()] == [
        ("ducky_get_status", "online"), ("workspace_list_dir", "Verse/")]


def test_internal_focus_steps_and_plan_emit_status_not_tool_cards() -> None:
    events: list[dict[str, Any]] = []
    s = aga.AgyStream("c4", "r4", events.append)
    _acp(s,
         _call("t1", "update_focus", {"focus": "Inspecting Verse files"}),
         _call("t1", "update_focus", status="completed", content=_out("OK")),
         _call("t2", "update_steps", {"steps": [{"title": "Read files", "status": "done"},
                                                {"title": "Fix bug", "status": "in_progress"}]}, status="completed"),
         {"sessionUpdate": "plan", "entries": [{"content": "Fix bug", "status": "completed"},
                                               {"content": "Test", "status": "in_progress"}]})
    assert [e for e in events if e["type"] in ("tool", "tool_done")] == []
    assert [e["text"] for e in events if e["type"] == "status"] == [
        "Inspecting Verse files", "Plan 1/2 · Fix bug", "Plan 1/2 · Test"]
    assert s.finalize_blocks() == []


def test_failed_tool_and_unfinished_tools_close() -> None:
    events: list[dict[str, Any]] = []
    s = aga.AgyStream("c5", "r5", events.append)
    _acp(s, _call("t1", "run_command", {"CommandLine": "ls"}),
         _call("t1", "run_command", status="failed", rawOutput="permission denied"),
         _call("t2", "view_file", {"AbsolutePath": "a.py"}))
    s.finish_unresolved_tools(cancelled=True)
    done = [e["tool"] for e in events if e["type"] == "tool_done"]
    assert [(d["name"], d["status"]) for d in done] == [("Bash", "error"), ("Read", "error")]
    assert done[0]["result"] == "permission denied" and "Cancelled" in done[1]["result"]


def test_acp_argv_uses_only_documented_flags() -> None:
    from backend.agy_acp import build_acp_argv

    argv = build_acp_argv(binary="agy", auto_approve=True, add_dir="D", extra_dirs=["D", "E"],
                          extra_args="--model x --output-format stream-json -c --foo 1")
    assert argv == ["agy", "acp", "--dangerously-skip-permissions", "--add-dir", "D", "--add-dir", "E", "--foo", "1"]
    assert build_acp_argv(binary="agy", auto_approve=False) == ["agy", "acp"]

def test_system_prompt_and_long_message_go_in_files(tmp_path) -> None:
    text = aga.build_prompt(tmp_path, "Be Ducky.", "x" * (aga.ARG_PROMPT_MAX + 1), resumed=False)
    assert (tmp_path / "instructions.md").read_text(encoding="utf-8") == "Be Ducky."
    assert (tmp_path / "message.md").is_file() and len(text) < 1000
    assert aga.build_prompt(tmp_path, "Be Ducky.", "hi", resumed=True) == "hi"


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
