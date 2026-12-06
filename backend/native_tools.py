"""Map Antigravity / Gemini CLI built-in tool calls onto Ducky's canonical names and arg keys.

Ducky's chat only breaks a file edit out as its own diff card (and names the file in the
activity footer) for ``Edit`` / ``Write`` / ``Read`` / ``Bash`` / ``Grep`` / ``Glob`` / ``ls``
with ``path`` / ``file_path`` / ``old_string`` / ``new_string`` / ``content`` / ``command``.
agy prints ``edit_file`` with ``Path`` / ``Target`` / ``Replacement``; Gemini CLI prints
``replace`` with ``file_path``; this turns both into the canonical shape. The original keys
stay too. MCP tools (``workspace_edit_file`` …) never match and pass through untouched.
"""

from __future__ import annotations

from typing import Any

_CANON = {
    **dict.fromkeys(("edit_file", "replace_file_content", "multi_replace_file_content", "replace", "Edit"), "Edit"),
    **dict.fromkeys(("write_file", "write_to_file", "Write"), "Write"),
    **dict.fromkeys(("read_file", "view_file", "Read"), "Read"),
    **dict.fromkeys(("run_command", "run_shell_command", "Bash"), "Bash"),
    **dict.fromkeys(("grep_search", "search_file_content", "Grep"), "Grep"),
    **dict.fromkeys(("find_by_name", "glob", "Glob"), "Glob"),
    **dict.fromkeys(("list_dir", "list_directory", "ls"), "ls"),
}
_PATH_KEYS = {
    "Edit": ("Path", "TargetFile", "file_path", "path"),
    "Write": ("Path", "TargetFile", "file_path", "path"),
    "Read": ("Path", "AbsolutePath", "file_path", "path"),
    "Grep": ("SearchPath", "Path", "path", "dir_path"),
    "Glob": ("SearchDirectory", "Path", "path", "dir_path"),
    "ls": ("DirectoryPath", "Path", "path", "dir_path"),
}
_EDIT_PAIRS = (("Target", "Replacement"), ("TargetContent", "ReplacementContent"), ("old_string", "new_string"))


def _first(args: dict[str, Any], *keys: str) -> Any:
    for k in keys:
        v = args.get(k)
        if v not in (None, ""):
            return v
    return None


def _edit_pair(args: dict[str, Any]) -> tuple[Any, Any] | None:
    for old, new in _EDIT_PAIRS:
        if args.get(old) is not None and args.get(new) is not None:
            return args[old], args[new]
    for key in ("Edits", "ReplacementChunks", "edits"):
        edits = args.get(key)
        # ponytail: only a one-edit list maps onto old/new; longer lists diff from the seeded baseline.
        if isinstance(edits, list) and len(edits) == 1 and isinstance(edits[0], dict):
            return _edit_pair(edits[0])
    return None


def normalize_native_tool(name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """(canonical name, args with canonical keys added); unknown tools come back as given."""
    canon = _CANON.get(name)
    if canon is None or not isinstance(args, dict):
        return name, args
    out = dict(args)
    if canon in _PATH_KEYS:
        path = _first(args, *_PATH_KEYS[canon])
        if path is not None:
            out["path"] = path
            if canon in ("Edit", "Write", "Read"):
                out["file_path"] = path
    if canon == "Edit":
        pair = _edit_pair(args)
        if pair is not None:
            out["old_string"], out["new_string"] = pair
    elif canon == "Write":
        content = _first(args, "Content", "CodeContent", "content")
        if content is not None:
            out["content"] = content
    elif canon == "Bash":
        command = _first(args, "CommandLine", "command")
        if command is not None:
            out["command"] = command
        desc = _first(args, "toolSummary", "description")
        if desc is not None:
            out["description"] = desc
    elif canon == "Grep":
        query = _first(args, "Query", "query", "pattern")
        if query is not None:
            out["query"] = query
    elif canon == "Glob":
        pattern = _first(args, "Pattern", "pattern", "query")
        if pattern is not None:
            out["pattern"] = out["query"] = pattern
    return canon, out


def seed_before_edit(name: str, args: dict[str, Any]) -> bool:
    """Give Ducky the file's pre-edit text so its diff card has a baseline. True when seeded."""
    if name not in ("Edit", "Write") or not isinstance(args, dict) or not (args.get("file_path") or args.get("path")):
        return False
    try:
        try:
            from backend.plugin_api import seed_before_edit as seed
        except ImportError:  # app older than backend.plugin_api
            from frontend.ui_web.verse_editor.agent_sync import seed_before_edit as seed
        seed(name, args)
        return True
    except Exception:
        return False
