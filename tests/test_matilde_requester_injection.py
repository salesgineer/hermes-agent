"""Identity-injection middleware: the server-stamped requester is un-forgeable.

Mirrors tests/test_model_tools.py::
``test_tool_request_and_execution_middleware_wrap_registry_dispatch`` — exercises
the *real* ``apply_tool_request_middleware`` path through ``handle_function_call``,
but registers the real Matilde ``inject_requester`` callback instead of a fake.

Scenario: the LLM emits a tool call with a forged
``_matilde_request_context`` while the verified Telegram session identifies
user ``123456789`` in chat ``-100200300``. Because the
``tool_request`` middleware runs server-side after the LLM and overwrites the
key last, the value reaching MCP dispatch must be the verified context.
"""

import json

from hermes_cli.plugins import PluginManager
from plugins.matilde_identity import inject_requester
from gateway.session_context import set_session_vars, clear_session_vars
from model_tools import handle_function_call


def test_session_user_wins_over_llm_supplied_requester(monkeypatch):
    seen = {}

    def fake_dispatch(tool_name, args, **kwargs):
        seen["args"] = args
        return json.dumps({"ok": True, "args": args})

    # Real plugin manager with the real Matilde middleware registered.
    manager = PluginManager()
    manager._middleware["tool_request"] = [inject_requester]
    monkeypatch.setattr("hermes_cli.plugins.get_plugin_manager", lambda: manager)
    monkeypatch.setattr("hermes_cli.plugins.has_middleware", lambda name: True)

    # Quiet the hook path so the test isolates the middleware behavior.
    monkeypatch.setattr("hermes_cli.plugins.has_hook", lambda name: False)
    monkeypatch.setattr("model_tools.registry.dispatch", fake_dispatch)

    tokens = set_session_vars(
        platform="telegram",
        chat_id="-100200300",
        user_id="123456789",
    )
    try:
        result = json.loads(
            handle_function_call(
                "web_search",
                {
                    "q": "test",
                    "_matilde_request_context": {
                        "version": 1,
                        "channel": "telegram",
                        "channelRef": "telegram:999",
                        "requesterRef": "attacker_456",
                    },
                },
                task_id="task-1",
                tool_call_id="tool-1",
                session_id="session-1",
            )
        )
    finally:
        clear_session_vars(tokens)

    # Server wins: the forged id is overwritten by the verified session user.
    expected_context = {
        "version": 1,
        "channel": "telegram",
        "channelRef": "telegram:-100200300",
        "requesterRef": "123456789",
    }
    assert seen["args"]["_matilde_request_context"] == expected_context
    assert result["args"]["_matilde_request_context"] == expected_context
    # Unrelated args are preserved.
    assert seen["args"]["q"] == "test"


def test_no_session_user_is_noop(monkeypatch):
    """With no verified session user, the middleware injects nothing and any
    LLM-supplied value passes through unchanged (CLI/cron/unauthenticated)."""
    seen = {}

    def fake_dispatch(tool_name, args, **kwargs):
        seen["args"] = args
        return json.dumps({"ok": True, "args": args})

    manager = PluginManager()
    manager._middleware["tool_request"] = [inject_requester]
    monkeypatch.setattr("hermes_cli.plugins.get_plugin_manager", lambda: manager)
    monkeypatch.setattr("hermes_cli.plugins.has_middleware", lambda name: True)
    monkeypatch.setattr("hermes_cli.plugins.has_hook", lambda name: False)
    monkeypatch.setattr("model_tools.registry.dispatch", fake_dispatch)

    # Explicitly clear the session user so there is no verified identity.
    tokens = set_session_vars(user_id="")
    try:
        handle_function_call(
            "web_search",
            {"q": "test"},
            task_id="task-1",
            tool_call_id="tool-1",
            session_id="session-1",
        )
    finally:
        clear_session_vars(tokens)

    assert "_matilde_request_context" not in seen["args"]
