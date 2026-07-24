"""Regression tests for trusted Telegram callback-prefix plugins."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.telegram.adapter import TelegramAdapter


def _adapter():
    return TelegramAdapter(PlatformConfig(enabled=True))


def _update(data="barca:gate:0"):
    query = SimpleNamespace(
        data=data,
        message=SimpleNamespace(
            chat_id=123,
            chat=SimpleNamespace(type="private"),
            message_thread_id=None,
        ),
        from_user=SimpleNamespace(id=882646441, first_name="Owner"),
        answer=AsyncMock(),
    )
    return SimpleNamespace(callback_query=query), query


@pytest.mark.asyncio
async def test_registered_prefix_dispatches_async_handler_before_builtins():
    adapter = _adapter()
    calls = []

    async def handler(**kwargs):
        calls.append(kwargs)

    adapter.register_callback_prefix("barca:", handler)
    update, query = _update()
    await adapter._handle_callback_query(update, SimpleNamespace())

    assert len(calls) == 1
    assert calls[0]["data"] == "barca:gate:0"
    assert calls[0]["adapter"] is adapter
    assert calls[0]["query"] is query


def test_same_handler_registration_is_idempotent():
    adapter = _adapter()

    def handler(**_kwargs):
        return None

    adapter.register_callback_prefix("barca:", handler)
    adapter.register_callback_prefix("barca:", handler)
    assert adapter._callback_prefix_handlers == {"barca:": handler}


@pytest.mark.parametrize("prefix", ["mp:", "ea:", "cl:", "update_prompt:"])
def test_builtin_prefix_collision_is_rejected(prefix):
    adapter = _adapter()
    with pytest.raises(ValueError, match="built-in"):
        adapter.register_callback_prefix(prefix, lambda **_kwargs: None)


def test_overlapping_plugin_prefix_is_rejected():
    adapter = _adapter()
    adapter.register_callback_prefix("barca:", lambda **_kwargs: None)
    with pytest.raises(ValueError, match="overlaps"):
        adapter.register_callback_prefix("barca:gate:", lambda **_kwargs: None)


@pytest.mark.asyncio
async def test_handler_failure_is_acknowledged_without_crashing_dispatch():
    adapter = _adapter()

    def handler(**_kwargs):
        raise RuntimeError("boom")

    adapter.register_callback_prefix("barca:", handler)
    update, query = _update()
    await adapter._handle_callback_query(update, SimpleNamespace())

    query.answer.assert_awaited_once_with(
        text="This action could not be completed.")


@pytest.mark.asyncio
async def test_dispatch_survives_adapter_built_without_init():
    """The registry read sits at the head of the built-in callback chain.

    Gateway tests construct adapters via object.__new__, so an unconditional
    attribute read here would break every built-in callback namespace.
    """
    adapter = object.__new__(TelegramAdapter)

    matched = await adapter._dispatch_registered_callback(
        "sc:once:confirm-1",
        update=SimpleNamespace(),
        context=SimpleNamespace(),
        query=SimpleNamespace(),
    )

    assert matched is False


def test_register_on_adapter_built_without_init():
    adapter = object.__new__(TelegramAdapter)
    handler = lambda **_kwargs: None

    adapter.register_callback_prefix("barca:", handler)

    assert adapter._callback_prefix_handlers == {"barca:": handler}
