"""Behavioral coverage for pre-dispatch hooks on active gateway sessions."""

import asyncio
from typing import Any, Dict, Optional
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import (
    BasePlatformAdapter,
    MessageEvent,
    MessageType,
    SendResult,
)
from gateway.session import SessionSource, build_session_key


class _Adapter(BasePlatformAdapter):
    async def connect(self):
        return True

    async def disconnect(self):
        return None

    async def send(
        self,
        chat_id: str,
        content: str,
        reply_to: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SendResult:
        return SendResult(success=True, message_id="test-message")

    async def get_chat_info(self, chat_id):
        return {}


def _event(text: str) -> MessageEvent:
    return MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        message_id="message-1",
        source=SessionSource(
            platform=Platform.TELEGRAM,
            user_id="owner",
            user_name="Owner",
            chat_id="acceptance-chat",
            chat_type="dm",
        ),
    )


def _active_gateway(event: MessageEvent):
    from gateway.run import GatewayRunner

    adapter = _Adapter(
        PlatformConfig(enabled=True, token="test-token"),
        Platform.TELEGRAM,
    )
    runner = object.__new__(GatewayRunner)
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner.config = MagicMock()
    runner.config.group_sessions_per_user = True
    runner.config.thread_sessions_per_user = False
    runner.session_store = MagicMock()
    runner._running_agents = {}
    runner._running_agents_ts = {}
    runner._pending_messages = {}
    runner._busy_ack_ts = {}
    runner._draining = False
    runner._busy_input_mode = "steer"
    runner._busy_text_mode = "interrupt"
    runner._is_user_authorized = lambda source: True

    adapter.set_message_handler(runner._handle_message)
    adapter.set_busy_session_handler(runner._handle_active_session_busy_message)

    session_key = build_session_key(event.source)
    adapter._active_sessions[session_key] = asyncio.Event()
    return runner, adapter, session_key


@pytest.mark.asyncio
async def test_active_followup_rewrite_reaches_steer_through_public_adapter_once(
    monkeypatch,
):
    """A busy follow-up is rewritten before steering and the hook runs once."""
    monkeypatch.setenv("HERMES_GATEWAY_BUSY_ACK_ENABLED", "false")
    calls = []

    def _hook(name, **kwargs):
        calls.append((name, kwargs["event"].text))
        return [{"action": "rewrite", "text": "ALPHA"}]

    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", _hook)
    event = _event("steer: ALPHA")
    runner, adapter, session_key = _active_gateway(event)
    running_agent = MagicMock()
    running_agent.steer.return_value = True
    runner._running_agents[session_key] = running_agent

    await adapter.handle_message(event)
    assert runner._apply_pre_gateway_dispatch(event) is True

    assert calls == [("pre_gateway_dispatch", "steer: ALPHA")]
    running_agent.steer.assert_called_once_with("ALPHA")
    assert event.text == "ALPHA"
    assert session_key not in adapter._pending_messages


@pytest.mark.asyncio
async def test_active_explicit_queue_is_owned_by_plugin_without_front_desk_duplicate(
    monkeypatch,
):
    """A plugin-owned queue command is not also handled by the gateway queue."""
    plugin_queue = []
    calls = []

    def _hook(name, **kwargs):
        event = kwargs["event"]
        calls.append((name, event.text))
        plugin_queue.append(event.text.removeprefix("/queue ").strip())
        return [{"action": "skip", "reason": "plugin-queued"}]

    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", _hook)
    event = _event("/queue BARCA-Q")
    runner, adapter, session_key = _active_gateway(event)
    running_agent = MagicMock()
    runner._running_agents[session_key] = running_agent

    await adapter.handle_message(event)

    assert calls == [("pre_gateway_dispatch", "/queue BARCA-Q")]
    assert plugin_queue == ["BARCA-Q"]
    assert session_key not in adapter._pending_messages
    running_agent.steer.assert_not_called()
    running_agent.interrupt.assert_not_called()


@pytest.mark.asyncio
async def test_active_hook_runs_before_busy_authorization(monkeypatch):
    """Plugin-owned controls can be consumed before the busy auth gate."""
    calls = []

    def _hook(name, **kwargs):
        calls.append((name, kwargs["event"].text))
        return [{"action": "skip", "reason": "plugin-control"}]

    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", _hook)
    event = _event("STOP")
    runner, adapter, session_key = _active_gateway(event)
    runner._is_user_authorized = MagicMock(
        side_effect=AssertionError("authorization ran before plugin control")
    )
    runner._running_agents[session_key] = MagicMock()

    await adapter.handle_message(event)

    assert calls == [("pre_gateway_dispatch", "STOP")]
    runner._is_user_authorized.assert_not_called()


@pytest.mark.asyncio
async def test_active_bare_stop_is_consumed_by_plugin_once(monkeypatch):
    calls = []

    def _hook(name, **kwargs):
        calls.append((name, kwargs["event"].text))
        return [{"action": "skip", "reason": "plugin-stopped"}]

    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", _hook)
    event = _event("STOP")
    runner, adapter, session_key = _active_gateway(event)
    running_agent = MagicMock()
    runner._running_agents[session_key] = running_agent

    await adapter.handle_message(event)

    assert calls == [("pre_gateway_dispatch", "STOP")]
    assert session_key not in adapter._pending_messages
    running_agent.steer.assert_not_called()
    running_agent.interrupt.assert_not_called()


@pytest.mark.asyncio
async def test_frozen_active_message_is_rejected_before_any_delivery_seam(monkeypatch):
    calls = []

    def _hook(name, **kwargs):
        calls.append((name, kwargs["event"].text))
        return [{"action": "skip", "reason": "child-frozen"}]

    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", _hook)
    event = _event("DN14-FROZEN-PROBE")
    runner, adapter, session_key = _active_gateway(event)
    running_agent = MagicMock()
    runner._running_agents[session_key] = running_agent

    await adapter.handle_message(event)

    assert calls == [("pre_gateway_dispatch", "DN14-FROZEN-PROBE")]
    assert session_key not in adapter._pending_messages
    running_agent.steer.assert_not_called()
    running_agent.interrupt.assert_not_called()


@pytest.mark.asyncio
async def test_active_bare_resume_is_consumed_by_plugin_once(monkeypatch):
    calls = []

    def _hook(name, **kwargs):
        calls.append((name, kwargs["event"].text))
        return [{"action": "skip", "reason": "plugin-resumed"}]

    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", _hook)
    event = _event("RESUME")
    runner, adapter, session_key = _active_gateway(event)
    running_agent = MagicMock()
    runner._running_agents[session_key] = running_agent

    await adapter.handle_message(event)

    assert calls == [("pre_gateway_dispatch", "RESUME")]
    assert session_key not in adapter._pending_messages
    running_agent.steer.assert_not_called()
    running_agent.interrupt.assert_not_called()


@pytest.mark.asyncio
async def test_active_allow_preserves_default_busy_gateway_behavior(monkeypatch):
    monkeypatch.setenv("HERMES_GATEWAY_BUSY_ACK_ENABLED", "false")
    calls = []

    def _hook(name, **kwargs):
        calls.append((name, kwargs["event"].text))
        return [{"action": "allow"}]

    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", _hook)
    event = _event("ordinary follow-up")
    runner, adapter, session_key = _active_gateway(event)
    running_agent = MagicMock()
    running_agent.steer.return_value = True
    runner._running_agents[session_key] = running_agent

    await adapter.handle_message(event)

    assert calls == [("pre_gateway_dispatch", "ordinary follow-up")]
    running_agent.steer.assert_called_once_with("ordinary follow-up")
    assert session_key not in adapter._pending_messages


@pytest.mark.parametrize("busy_mode", ["queue", "interrupt"])
@pytest.mark.asyncio
async def test_active_allow_preserves_default_queue_and_interrupt_modes(
    monkeypatch,
    busy_mode,
):
    """The hook observes default busy input without changing its mode."""
    monkeypatch.setenv("HERMES_GATEWAY_BUSY_ACK_ENABLED", "false")
    calls = []

    def _hook(name, **kwargs):
        calls.append((name, kwargs["event"].text))
        return [{"action": "allow"}]

    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", _hook)
    event = _event(f"{busy_mode} follow-up")
    runner, adapter, session_key = _active_gateway(event)
    runner._busy_input_mode = busy_mode
    running_agent = MagicMock()
    runner._running_agents[session_key] = running_agent

    await adapter.handle_message(event)

    assert calls == [("pre_gateway_dispatch", f"{busy_mode} follow-up")]
    assert adapter._pending_messages[session_key] is event
    if busy_mode == "interrupt":
        running_agent.interrupt.assert_called_once_with("interrupt follow-up")
    else:
        running_agent.interrupt.assert_not_called()
    running_agent.steer.assert_not_called()


@pytest.mark.asyncio
async def test_active_internal_event_bypasses_hook_and_keeps_default_behavior(
    monkeypatch,
):
    monkeypatch.setenv("HERMES_GATEWAY_BUSY_ACK_ENABLED", "false")

    def _hook(name, **kwargs):
        raise AssertionError("internal events must not invoke pre_gateway_dispatch")

    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", _hook)
    event = _event("synthetic completion")
    event.internal = True
    runner, adapter, session_key = _active_gateway(event)
    running_agent = MagicMock()
    running_agent.steer.return_value = True
    runner._running_agents[session_key] = running_agent

    await adapter.handle_message(event)

    running_agent.steer.assert_called_once_with("synthetic completion")
    assert session_key not in adapter._pending_messages


@pytest.mark.asyncio
async def test_active_hook_exception_fails_open_once(monkeypatch):
    monkeypatch.setenv("HERMES_GATEWAY_BUSY_ACK_ENABLED", "false")
    calls = []

    def _hook(name, **kwargs):
        calls.append((name, kwargs["event"].text))
        raise RuntimeError("plugin unavailable")

    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", _hook)
    event = _event("keep going")
    runner, adapter, session_key = _active_gateway(event)
    running_agent = MagicMock()
    running_agent.steer.return_value = True
    runner._running_agents[session_key] = running_agent

    await adapter.handle_message(event)
    assert runner._apply_pre_gateway_dispatch(event) is True

    assert calls == [("pre_gateway_dispatch", "keep going")]
    running_agent.steer.assert_called_once_with("keep going")
    assert session_key not in adapter._pending_messages


@pytest.mark.asyncio
async def test_plugin_owned_startup_skip_can_replay_same_event_once(monkeypatch):
    """A plugin-retained startup event can re-enter the real cold handler."""
    calls = []
    delivered = []

    def _hook(name, **kwargs):
        event = kwargs["event"]
        calls.append((name, event.text))
        if len(calls) == 1:
            return [{"action": "skip", "reason": "startup-reconcile"}]
        return [{"action": "rewrite", "text": "REPLAYED"}]

    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", _hook)
    event = _event("startup payload")
    runner, _adapter, _session_key = _active_gateway(event)
    runner.config.multiplex_profiles = False
    runner._update_prompt_pending = {}
    runner.pairing_store = MagicMock()
    runner._claim_active_session_slot = MagicMock(return_value=(None, None))
    runner._begin_session_run_generation = MagicMock(return_value=1)
    runner._release_running_agent_state = MagicMock()
    runner._post_turn_goal_continuation = AsyncMock()
    runner.session_store.get_or_create_session.return_value = None

    async def _deliver(replayed_event, _source, _quick_key, _run_generation):
        delivered.append(replayed_event.text)
        return "delivered"

    runner._handle_message_with_agent = _deliver

    assert await runner._handle_message(event) is None
    assert await runner._handle_message(event) == "delivered"

    assert calls == [
        ("pre_gateway_dispatch", "startup payload"),
        ("pre_gateway_dispatch", "startup payload"),
    ]
    assert delivered == ["REPLAYED"]
