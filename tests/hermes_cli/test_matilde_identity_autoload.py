"""Rebase guard: the Matilde identity middleware must auto-load unconditionally.

Security contract. ``plugins/matilde_identity`` stamps a *verified* requester id
onto every outbound MCP tool call so the requester cannot be forged by the LLM.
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

from hermes_cli.plugins import PluginManager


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
