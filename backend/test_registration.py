from __future__ import annotations

from typing import Any

from backend import register

# Model generations Google no longer serves; a key test on one rejects a good key.
RETIRED_PREFIXES = ("gemini-1.0", "gemini-1.5", "gemini-pro-vision")


class _RecordingApi:
    """Captures what the plugin contributes, standing in for the host registry."""

    def __init__(self) -> None:
        self.providers: dict[str, dict[str, Any]] = {}
        self.coding_agents: dict[str, dict[str, Any]] = {}
        self.ide_hookups: list[str] = []
        self.tools: dict[str, dict[str, Any]] = {}
        self.logs: list[str] = []

    def register_llm_provider(self, provider_id: str, **kw: Any) -> None:
        self.providers[provider_id] = kw

    def register_coding_agent(self, agent_id: str, **kw: Any) -> None:
        self.coding_agents[agent_id] = kw

    def register_ide_hookup(self, kind: str, **_kw: Any) -> None:
        self.ide_hookups.append(kind)

    def tool(self, fn: Any = None, *, name: str = "", **kw: Any) -> Any:
        def _reg(func: Any) -> Any:
            self.tools[name or func.__name__] = {"fn": func, **kw}
            return func

        return _reg(fn) if fn is not None else _reg

    def log(self, message: str) -> None:
        self.logs.append(message)


def _registered() -> _RecordingApi:
    api = _RecordingApi()
    register(api)
    return api


def test_the_key_test_uses_a_model_the_api_still_serves() -> None:
    """A retired test model makes Ducky reject a perfectly valid API key."""
    model = _registered().providers["gemini"]["test_key_model"]

    assert not model.startswith(RETIRED_PREFIXES)


def test_auto_approve_is_exposed_as_a_setting() -> None:
    defaults = _registered().coding_agents["antigravity"]["settings_defaults"]

    assert defaults["auto_approve"] is True


def test_antigravity_is_the_only_coding_agent_and_the_key_still_reads_quota_errors() -> None:
    """Gemini CLI is gone: Google refuses personal accounts there."""
    api = _registered()
    assert list(api.coding_agents) == ["antigravity"]
    assert api.providers["gemini"]["is_quota_error"]("429 Too Many Requests")


def test_antigravity_image_tool_is_registered_for_all_duckies() -> None:
    api = _registered()
    assert "antigravity_image" in api.tools
    entry = api.tools["antigravity_image"]
    assert entry["listener"] is False
    assert callable(entry["visible"])
    assert "antigravity" in entry["intent"]
