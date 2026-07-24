"""Control tokens are hard boundaries for Telegram text batching.

Telegram may DELIVER separately-sent messages as one burst (owner-side network
delay), so arrival timing reflects transport, not user intent.  A registered
control token must therefore dispatch as its own MessageEvent no matter how it
arrives, while ordinary text keeps the existing timing-based aggregation.
"""

import asyncio

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import MessageEvent, MessageType, SessionSource
from plugins.platforms.telegram.adapter import TelegramAdapter


def _make_adapter(register: bool = True):
    """Minimal TelegramAdapter, built the way the gateway suite builds them."""
    config = PlatformConfig(enabled=True, token="test-token")
    adapter = object.__new__(TelegramAdapter)
    adapter._platform = Platform.TELEGRAM
    adapter.config = config
    adapter._pending_text_batches = {}
    adapter._pending_text_batch_tasks = {}
    adapter._text_batch_delay_seconds = 0.1  # fast for tests
    adapter._active_sessions = {}
    adapter._pending_messages = {}
    adapter.handle_message = _RecordingHandler()
    if register:
        adapter.register_text_batch_boundary(
            "barca",
            exact_tokens=("STOP", "RESUME", "stop"),
            leading_tokens=("/queue",),
        )
    return adapter


class _RecordingHandler:
    """Async handle_message stub that records dispatch order."""

    def __init__(self):
        self.texts = []
        self.events = []

    async def __call__(self, event):
        self.texts.append(event.text)
        self.events.append(event)


def _event(text: str, message_id: str, chat_id: str = "12345") -> MessageEvent:
    return MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        message_id=message_id,
        source=SessionSource(platform=Platform.TELEGRAM, chat_id=chat_id, chat_type="dm"),
    )


def _burst(adapter, *pairs):
    """Enqueue every event in a single event-loop tick (one batch window)."""
    for index, text in enumerate(pairs):
        adapter._enqueue_text_event(_event(text, message_id=str(1000 + index)))


async def _settle():
    await asyncio.sleep(0.3)


class TestControlTokenBoundaries:
    @pytest.mark.asyncio
    async def test_burst_delivery_keeps_stop_alone(self):
        """Distinct messages delivered as one burst: STOP still stands alone."""
        adapter = _make_adapter()

        _burst(adapter, "please deploy the thing", "STOP", "actually hold on")
        await _settle()

        assert adapter.handle_message.texts == [
            "please deploy the thing",
            "STOP",
            "actually hold on",
        ]

    @pytest.mark.asyncio
    async def test_burst_text_then_stop_dispatches_text_first(self):
        adapter = _make_adapter()

        _burst(adapter, "run the migration", "STOP")
        await _settle()

        assert adapter.handle_message.texts == ["run the migration", "STOP"]

    @pytest.mark.asyncio
    async def test_burst_stop_then_text_dispatches_stop_first(self):
        adapter = _make_adapter()

        _burst(adapter, "STOP", "sorry, wrong window")
        await _settle()

        assert adapter.handle_message.texts == ["STOP", "sorry, wrong window"]

    @pytest.mark.asyncio
    async def test_burst_queue_command_dispatches_alone(self):
        adapter = _make_adapter()

        _burst(adapter, "context for the next task", "/queue echo X")
        await _settle()

        assert adapter.handle_message.texts == [
            "context for the next task",
            "/queue echo X",
        ]
        assert adapter.handle_message.texts[-1].startswith("/queue")

    @pytest.mark.asyncio
    async def test_two_control_tokens_never_merge(self):
        adapter = _make_adapter()

        _burst(adapter, "STOP", "RESUME")
        await _settle()

        assert adapter.handle_message.texts == ["STOP", "RESUME"]

    @pytest.mark.asyncio
    async def test_control_token_is_never_appended_to(self):
        """A control token must not sit in the buffer waiting for more text."""
        adapter = _make_adapter()

        adapter._enqueue_text_event(_event("stop", message_id="1"))
        assert adapter._pending_text_batches == {}
        await _settle()

        assert adapter.handle_message.texts == ["stop"]

    @pytest.mark.asyncio
    async def test_control_prefix_inside_longer_text_is_not_a_boundary(self):
        """Matching mirrors classify(): bare equality / leading command only."""
        adapter = _make_adapter()

        _burst(adapter, "STOP the deploy please", "and tell me why")
        await _settle()

        assert adapter.handle_message.texts == [
            "STOP the deploy please\nand tell me why"
        ]


class TestUnregisteredBehaviourUnchanged:
    @pytest.mark.asyncio
    async def test_without_registration_control_tokens_still_merge(self):
        """No registration -> byte-identical to today's aggregation."""
        adapter = _make_adapter(register=False)

        _burst(adapter, "STOP", "and also this")
        await _settle()

        assert adapter.handle_message.texts == ["STOP\nand also this"]

    @pytest.mark.asyncio
    async def test_object_new_adapter_does_not_raise_on_enqueue(self):
        """Adapters built via object.__new__ lack the registry attribute."""
        adapter = _make_adapter(register=False)
        assert not hasattr(adapter, "_text_batch_boundary_tokens")

        adapter._enqueue_text_event(_event("STOP", message_id="1"))
        await _settle()

        assert adapter.handle_message.texts == ["STOP"]

    @pytest.mark.asyncio
    async def test_long_message_split_still_aggregates(self):
        """Registration must not disturb split reconstruction."""
        adapter = _make_adapter()

        _burst(
            adapter,
            "This is part one of a long",
            "message that was split by Telegram.",
        )
        await _settle()

        assert adapter.handle_message.texts == [
            "This is part one of a long\nmessage that was split by Telegram."
        ]


class TestRegistrationValidation:
    def _adapter(self):
        return TelegramAdapter(PlatformConfig(enabled=True))

    def test_same_registration_is_idempotent(self):
        adapter = self._adapter()
        adapter.register_text_batch_boundary(
            "barca", exact_tokens=("STOP", "RESUME"), leading_tokens=("/queue",)
        )
        adapter.register_text_batch_boundary(
            "barca", exact_tokens=("RESUME", "STOP"), leading_tokens=("/queue",)
        )
        assert adapter._text_batch_boundary_tokens == {
            "barca": (frozenset({"STOP", "RESUME"}), frozenset({"/queue"}))
        }

    def test_conflicting_reregistration_is_rejected(self):
        adapter = self._adapter()
        adapter.register_text_batch_boundary("barca", exact_tokens=("STOP",))
        with pytest.raises(ValueError, match="already registered"):
            adapter.register_text_batch_boundary("barca", exact_tokens=("HALT",))

    @pytest.mark.parametrize("name", ["", "  ", None, 5, "x" * 65, "na\nme"])
    def test_bad_name_is_rejected(self, name):
        adapter = self._adapter()
        with pytest.raises((ValueError, TypeError)):
            adapter.register_text_batch_boundary(name, exact_tokens=("STOP",))

    @pytest.mark.parametrize(
        "tokens", ["STOP", ("",), (None,), ("with space",), ("x" * 65,), (b"STOP",)]
    )
    def test_bad_tokens_are_rejected(self, tokens):
        adapter = self._adapter()
        with pytest.raises((ValueError, TypeError)):
            adapter.register_text_batch_boundary("barca", exact_tokens=tokens)

    def test_empty_registration_is_rejected(self):
        adapter = self._adapter()
        with pytest.raises(ValueError, match="at least one"):
            adapter.register_text_batch_boundary("barca")

    def test_multiple_namespaces_coexist(self):
        adapter = self._adapter()
        adapter.register_text_batch_boundary("barca", exact_tokens=("STOP",))
        adapter.register_text_batch_boundary("other", leading_tokens=("/halt",))
        assert set(adapter._text_batch_boundary_tokens) == {"barca", "other"}
