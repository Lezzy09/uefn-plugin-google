"""Antigravity / Gemini CLI built-in tools reach Ducky under canonical names and arg keys,
so file edits break out as diff cards instead of folding into one ``N tools`` accordion."""

from __future__ import annotations

import json
import sys
import threading
import types
from typing import Any

import pytest

from backend import antigravity_adapter as aga
from backend import gemini_cli_adapter as gca
from backend.native_tools import normalize_native_tool


def _up(i: int, state: str, kind: str, **kw: Any) -> dict[str, Any]:
    return {"event": "step_update", "step_update": {"conversation_id": "conv-9", "step_index": i,
                                                    "state": state, "step_type": kind, **kw}}


@pytest.fixture
def host(monkeypatch):
    """Stand-in for Ducky's agent_sync: records seeds and returns a fileEdit for Edit/Write."""
    seeds: list[tuple[str, dict[str, Any]]] = []

    def meta(name: str, args: dict[str, Any], result: str):
        if name in ("Edit", "Write") and args.get("file_path"):
            return {"path": args["file_path"], "old": args.get("old_string"), "new": args.get("new_string")}
        return None

    mod = types.ModuleType("frontend.ui_web.verse_editor.agent_sync")
    mod.file_edit_meta_for_stream = meta
    mod.seed_before_edit = lambda name, args: seeds.append((name, dict(args)))
    for pkg in ("frontend", "frontend.ui_web", "frontend.ui_web.verse_editor"):
        monkeypatch.setitem(sys.modules, pkg, sys.modules.get(pkg) or types.ModuleType(pkg))
    monkeypatch.setitem(sys.modules, "frontend.ui_web.verse_editor.agent_sync", mod)
    return seeds


@pytest.mark.parametrize("raw, args, name, want", [
    ("edit_file", {"Path": "a.py", "Target": "x", "Replacement": "y"}, "Edit",
     {"path": "a.py", "file_path": "a.py", "old_string": "x", "new_string": "y"}),
    ("edit_file", {"Path": "a.py", "Edits": [{"Target": "x", "Replacement": "y"}]}, "Edit",
     {"path": "a.py", "file_path": "a.py", "old_string": "x", "new_string": "y"}),
    ("replace_file_content", {"TargetFile": "b.py", "TargetContent": "1", "ReplacementContent": "2"}, "Edit",
     {"path": "b.py", "file_path": "b.py", "old_string": "1", "new_string": "2"}),
    ("replace", {"file_path": "c.py", "old_string": "o", "new_string": "n"}, "Edit",
     {"path": "c.py", "file_path": "c.py", "old_string": "o", "new_string": "n"}),
    ("write_file", {"Path": "d.py", "Content": "hi"}, "Write", {"path": "d.py", "file_path": "d.py", "content": "hi"}),
    ("write_to_file", {"TargetFile": "d.py", "CodeContent": "hi"}, "Write",
     {"path": "d.py", "file_path": "d.py", "content": "hi"}),
    ("read_file", {"Path": "e.py"}, "Read", {"path": "e.py", "file_path": "e.py"}),
    ("view_file", {"AbsolutePath": "e.py"}, "Read", {"path": "e.py", "file_path": "e.py"}),
    ("run_command", {"CommandLine": "git status", "toolSummary": "check git"}, "Bash",
     {"command": "git status", "description": "check git"}),
    ("run_shell_command", {"command": "ls"}, "Bash", {"command": "ls"}),
    ("grep_search", {"Query": "foo", "SearchPath": "src"}, "Grep", {"query": "foo", "path": "src"}),
    ("search_file_content", {"pattern": "foo"}, "Grep", {"query": "foo"}),
    ("find_by_name", {"Pattern": "*.py", "SearchDirectory": "src"}, "Glob",
     {"pattern": "*.py", "query": "*.py", "path": "src"}),
    ("list_dir", {"DirectoryPath": "src"}, "ls", {"path": "src"}),
    ("list_directory", {"dir_path": "src"}, "ls", {"path": "src"}),
    ("view_file", {"AbsolutePath": "h.tsx", "StartLine": 1, "EndLine": 450}, "Read",
     {"file_path": "h.tsx", "start_line": 1, "end_line": 450}),
    ("read_file", {"file_path": "h.tsx", "offset": 10, "limit": 5}, "Read",
     {"start_line": 10, "offset": 10, "limit": 5}),
    ("grep_search", {"Query": "foo", "SearchPath": "src"}, "Grep", {"query": "foo", "pattern": "foo"}),
    ("search_file_content", {"pattern": "foo", "dir_path": "src"}, "Grep", {"pattern": "foo", "path": "src"}),
    ("glob", {"pattern": "*.ts", "dir_path": "src"}, "Glob", {"pattern": "*.ts", "query": "*.ts", "path": "src"}),
])
def test_native_tools_get_canonical_names_and_keys(raw, args, name, want) -> None:
    got_name, got = normalize_native_tool(raw, args)
    assert got_name == name
    assert {k: got[k] for k in want} == want
    assert all(got[k] == v for k, v in args.items())  # original keys stay


def test_multi_edit_keeps_path_but_no_single_old_new() -> None:
    name, args = normalize_native_tool("edit_file", {"Path": "a.py", "Edits": [
        {"Target": "1", "Replacement": "2"}, {"Target": "3", "Replacement": "4"}]})
    assert name == "Edit" and args["file_path"] == "a.py" and "old_string" not in args


@pytest.mark.parametrize("name", ["workspace_edit_file", "ducky_create_plan", "uefn2/edit_file"])
def test_mcp_tools_pass_through(name) -> None:
    args = {"Path": "x"}
    assert normalize_native_tool(name, args) == (name, args)


def test_agy_edit_breaks_out_with_file_edit_and_seeds_first(host) -> None:
    events: list[dict[str, Any]] = []
    s = aga.AgyStream("c", "r", events.append)
    edit = {"name": "edit_file", "parameters": {"Path": "a.py", "Target": "x", "Replacement": "y"}}
    for line in [
        _up(1, "ACTIVE", "tool", tool_name="edit_file", tool_info=edit),
        _up(1, "DONE", "tool", tool_name="edit_file", tool_info={**edit, "output": "ok"}),
    ]:
        s.on_line(json.dumps(line))
    tools = [e for e in events if e["type"] in ("tool", "tool_done")]
    assert [(e["type"], e["tool"]["name"]) for e in tools] == [("tool", "Edit"), ("tool_done", "Edit")]
    assert tools[0]["tool"]["arguments"]["file_path"] == "a.py"
    assert tools[1]["tool"]["fileEdit"] == {"path": "a.py", "old": "x", "new": "y"}
    block = s.finalize_blocks()[0]
    assert block["name"] == "Edit" and block["arguments"]["old_string"] == "x"
    assert block["file_edit"] == {"path": "a.py", "old": "x", "new": "y"}
    assert [(n, a["file_path"]) for n, a in host] == [("Edit", "a.py")]


def test_agy_late_args_are_normalized_and_seeded_before_done(host) -> None:
    events: list[dict[str, Any]] = []
    s = aga.AgyStream("c", "r", events.append)
    args = {"Path": "w.py", "Content": "hello"}
    for line in [
        _up(1, "ACTIVE", "tool", tool_name="write_file", tool_info={}),
        _up(1, "ACTIVE", "tool", tool_name="write_file", tool_info={"parameters": args}),
        _up(1, "DONE", "tool", tool_name="write_file", tool_info={"parameters": args, "output": "ok"}),
        _up(2, "ACTIVE", "tool", tool_name="tool", tool_info={}),
        _up(2, "DONE", "tool", tool_name="run_command",
            tool_info={"parameters": {"CommandLine": "pytest", "toolSummary": "run tests"}, "output": "1 passed"}),
    ]:
        s.on_line(json.dumps(line))
    done = [e["tool"] for e in events if e["type"] == "tool_done"]
    assert done[0]["name"] == "Write" and done[0]["arguments"]["content"] == "hello"
    assert done[0]["fileEdit"]["path"] == "w.py"
    assert done[1]["name"] == "Bash" and done[1]["arguments"]["command"] == "pytest"
    assert done[1]["arguments"]["description"] == "run tests" and "fileEdit" not in done[1]
    assert [n for n, _ in host] == ["Write"]  # seeded once, never for Bash


def test_agy_edit_first_seen_done_is_not_seeded(host) -> None:
    s = aga.AgyStream("c", "r", lambda e: None)
    s.on_line(json.dumps(_up(1, "DONE", "tool", tool_name="edit_file",
                             tool_info={"parameters": {"Path": "a.py", "Edits": [{"Target": "x", "Replacement": "y"}]}})))
    assert host == []  # the file is already edited: a seed now would be a wrong baseline
    assert s.finalize_blocks()[0]["arguments"]["new_string"] == "y"


def test_agy_unwrapped_mcp_tool_unchanged(host) -> None:
    events: list[dict[str, Any]] = []
    s = aga.AgyStream("c", "r", events.append)
    tool = {"name": "call_mcp_tool", "parameters": {"ServerName": "uefn", "ToolName": "workspace_edit_file",
                                                    "Arguments": {"path": "a.verse", "old_text": "1", "new_text": "2"}}}
    s.on_line(json.dumps(_up(1, "DONE", "tool", tool_name="call_mcp_tool", tool_info={**tool, "output": "ok"})))
    done = [e["tool"] for e in events if e["type"] == "tool_done"][0]
    assert done["name"] == "workspace_edit_file"
    assert done["arguments"] == {"path": "a.verse", "old_text": "1", "new_text": "2"}
    assert host == []


def test_gemini_cli_native_tools_normalized(host) -> None:
    events: list[dict[str, Any]] = []
    s = gca._GeminiStream("c", "r", events.append)
    for tid, name, params in [
        ("1", "write_file", {"file_path": "w.py", "content": "hi"}),
        ("2", "replace", {"file_path": "r.py", "old_string": "a", "new_string": "b"}),
        ("3", "read_file", {"file_path": "r.py"}),
        ("4", "run_shell_command", {"command": "ls", "description": "list"}),
    ]:
        s.on_line(json.dumps({"type": "tool_use", "tool_id": tid, "tool_name": name, "parameters": params}))
        s.on_line(json.dumps({"type": "tool_result", "tool_id": tid, "status": "success", "output": "ok"}))
    done = [e["tool"] for e in events if e["type"] == "tool_done"]
    assert [d["name"] for d in done] == ["Write", "Edit", "Read", "Bash"]
    assert done[0]["fileEdit"]["path"] == "w.py" and done[1]["fileEdit"] == {"path": "r.py", "old": "a", "new": "b"}
    assert done[2]["arguments"]["path"] == "r.py" and done[3]["arguments"]["command"] == "ls"
    assert [n for n, _ in host] == ["Write", "Edit"]


def test_done_response_thinking_fallback_without_duplicates() -> None:
    events: list[dict[str, Any]] = []
    s = aga.AgyStream("c", "r", events.append)
    for line in [
        _up(1, "DONE", "agent_response", thinking="Plan it.", text="Done."),
        _up(2, "ACTIVE", "agent_response", thinking_delta="Streamed."),
        _up(2, "DONE", "agent_response", thinking="Streamed.", text="Again."),
    ]:
        s.on_line(json.dumps(line))
    s.flush_stream()
    assert "".join(e["text"] for e in events if e["type"] == "thinking") == "Plan it.Streamed."


def test_gemini_cli_thoughts_get_a_duration_and_summary_shape() -> None:
    s = gca._GeminiStream("c", "r", lambda e: None)
    s.on_line(json.dumps({"type": "thought", "value": {"subject": "Plan", "description": "read it"}}))
    s.on_line(json.dumps({"type": "message", "role": "assistant", "thought": True, "content": " more"}))
    s.on_line(json.dumps({"type": "message", "role": "assistant", "content": "Done."}))
    s.on_line(json.dumps({"type": "tool_use", "tool_id": "1", "tool_name": "read_file",
                          "parameters": {"file_path": "a"}}))
    thinking = s.finalize_blocks()[0]
    assert thinking["text"] == "**Plan** read it more" and thinking["duration_ms"] >= 1
    assert "".join(s.text_parts) == "Done."


def _beat(state: aga.AgyStream) -> list[str]:
    seen: list[str] = []
    state._emit = lambda e: seen.append(e["text"])  # type: ignore[method-assign]
    state.last_seen -= 1.0
    stop = threading.Event()
    aga.watch_stall(state, stop, None, idle_s=60, poll=0.01, heartbeat_s=0.5)
    stop.wait(0.3)
    stop.set()
    return seen


def test_heartbeat_names_the_last_phase() -> None:
    state = aga.AgyStream("chat1", "r", lambda e: None)
    state._last_status = "Plan 1/2 · Fix bug"
    seen = _beat(state)
    assert seen and seen[0].startswith("Plan 1/2 · Fix bug (") and seen[0].endswith("s)…")


def test_heartbeat_falls_back_without_a_phase() -> None:
    seen = _beat(aga.AgyStream("chat1", "r", lambda e: None))
    assert seen and seen[0].startswith("Waiting on Antigravity (")
