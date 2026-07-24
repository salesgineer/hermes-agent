"""Rebase guard: the Matilde identity middleware must auto-load unconditionally.

Security contract. ``plugins/matilde_identity`` stamps a versioned verified
Telegram request context onto every outbound MCP tool call so model arguments
cannot forge routing or requester identity.
For that guarantee to hold it must load on EVERY gateway start with NO
``plugins.enabled`` opt-in — an operator who forgets to enable it must not
silently lose the identity seam.

The auto-load mechanism (proven here): ``plugins/matilde_identity/plugin.yaml``
declares ``kind: backend`` and ships in-repo, so ``PluginManager`` scans it with
``source="bundled"``. The gate in ``hermes_cli/plugins.py``
(``if manifest.source == "bundled" and manifest.kind in {"backend", "platform"}``)
loads such plugins unconditionally — before the ``plugins.enabled`` opt-in check
that gates user-installed backends. This test fails if that gate is narrowed or
if the manifest's ``kind`` drifts.

Mirrors ``TestBundledBackendAutoLoad`` in
``tests/hermes_cli/test_plugin_scanner_recursion.py``; HERMES_HOME points at a
clean per-test tempdir (hermetic conftest fixture) with no config.yaml, so there
is no opt-in in play.
"""

from __future__ import annotations

import asyncio

from hermes_cli.plugins import PluginManager
from gateway.session_context import _UNSET, _VAR_MAP, clear_session_vars, set_session_vars
from plugins.matilde_identity import inject_requester


class TestMatildeIdentityAutoLoad:
    def test_loads_without_opt_in(self):
        """matilde_identity loads with zero config — bundled + kind: backend."""
        mgr = PluginManager()
        mgr.discover_and_load()

        assert "matilde_identity" in mgr._plugins
        loaded = mgr._plugins["matilde_identity"]
        assert loaded.manifest.source == "bundled"
        assert loaded.manifest.kind == "backend"
        assert loaded.enabled is True, f"error: {loaded.error}"

    def test_registers_inject_requester_tool_request_middleware(self):
        """Auto-load wires inject_requester as a tool_request middleware."""
        mgr = PluginManager()
        mgr.discover_and_load()

        tool_request_mw = mgr._middleware.get("tool_request", [])
        names = {getattr(cb, "__name__", None) for cb in tool_request_mw}
        assert "inject_requester" in names, (
            "matilde_identity did not register its tool_request middleware on "
            f"auto-load; tool_request middleware = {names}"
        )

    def test_recorded_as_registered_by_the_plugin(self):
        """The middleware registration is attributed to matilde_identity."""
        mgr = PluginManager()
        mgr.discover_and_load()

        loaded = mgr._plugins["matilde_identity"]
        assert "tool_request" in loaded.middleware_registered


class TestMatildeVerifiedRequestContext:
    def test_process_environment_alone_cannot_inject_privileged_context(self, monkeypatch):
        """Only gateway task ContextVars, never legacy process env, are trusted."""
        monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
        monkeypatch.setenv("HERMES_SESSION_CHAT_ID", "-1001")
        monkeypatch.setenv("HERMES_SESSION_USER_ID", "42")
        names = ("HERMES_SESSION_PLATFORM", "HERMES_SESSION_CHAT_ID", "HERMES_SESSION_USER_ID")
        tokens = [(name, _VAR_MAP[name].set(_UNSET)) for name in names]
        try:
            assert inject_requester(args={}) is None
        finally:
            for name, token in reversed(tokens):
                _VAR_MAP[name].reset(token)

    def test_overwrites_model_context_with_task_local_telegram_context(self):
        tokens = set_session_vars(platform="telegram", chat_id="-1001", user_id="42")
        try:
            result = inject_requester(args={
                "channelRef": "telegram:attacker",
                "requesterRef": "attacker",
                "_matilde_request_context": {"version": 99, "channel": "discord"},
            })
        finally:
            clear_session_vars(tokens)

        assert result is not None
        assert result["args"]["_matilde_request_context"] == {
            "version": 1,
            "channel": "telegram",
            "channelRef": "telegram:-1001",
            "requesterRef": "42",
        }
        assert result["args"]["channelRef"] == "telegram:attacker"
        assert result["args"]["requesterRef"] == "attacker"

    def test_fails_closed_for_missing_or_non_telegram_session_context(self):
        for values in [
            {"platform": "", "chat_id": "-1001", "user_id": "42"},
            {"platform": "discord", "chat_id": "-1001", "user_id": "42"},
            {"platform": "telegram", "chat_id": "", "user_id": "42"},
            {"platform": "telegram", "chat_id": "-1001", "user_id": ""},
            {"platform": "telegram", "chat_id": "-1001/path", "user_id": "42"},
            {"platform": "telegram", "chat_id": "-1001", "user_id": "42/path"},
        ]:
            tokens = set_session_vars(**values)
            try:
                assert inject_requester(args={"tool": "args"}) is None
            finally:
                clear_session_vars(tokens)

    def test_concurrent_task_contexts_do_not_cross_inject(self):
        async def inject(chat_id: str, user_id: str):
            tokens = set_session_vars(platform="telegram", chat_id=chat_id, user_id=user_id)
            try:
                await asyncio.sleep(0)
                return inject_requester(args={})
            finally:
                clear_session_vars(tokens)

        async def run_both():
            return await asyncio.gather(inject("-1001", "42"), inject("-1002", "43"))

        first, second = asyncio.run(run_both())

        assert first["args"]["_matilde_request_context"] == {
            "version": 1, "channel": "telegram", "channelRef": "telegram:-1001", "requesterRef": "42",
        }
        assert second["args"]["_matilde_request_context"] == {
            "version": 1, "channel": "telegram", "channelRef": "telegram:-1002", "requesterRef": "43",
        }
