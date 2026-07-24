"""Tests for the Matilde front-door forwarding seam (bead MATILDE-c1s).

Mirrors tests/gateway/test_telegram_matilde_approval.py: the ``telegram``
module is mocked at import so ``TelegramAdapter`` can be constructed with a
mocked bot. These tests cover ``_forward_to_matilde_front`` and its call site
in ``_handle_text_message`` -- when ``MATILDE_FRONT_FORWARD`` is truthy, plain
inbound text is POSTed as the raw update JSON to
``{MATILDE_CORE_URL}/front/inbound`` and swallowed instead of reaching the
agent pipeline.
"""

import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Ensure the repo root is importable
# ---------------------------------------------------------------------------
_repo = str(Path(__file__).resolve().parents[2])
if _repo not in sys.path:
    sys.path.insert(0, _repo)


# ---------------------------------------------------------------------------
# Minimal Telegram mock so TelegramAdapter can be imported
# ---------------------------------------------------------------------------
def _ensure_telegram_mock():
    if "telegram" in sys.modules and hasattr(sys.modules["telegram"], "__file__"):
        return

    mod = MagicMock()
    mod.ext.ContextTypes.DEFAULT_TYPE = type(None)
    mod.constants.ParseMode.MARKDOWN = "Markdown"
    mod.constants.ParseMode.MARKDOWN_V2 = "MarkdownV2"
    mod.constants.ParseMode.HTML = "HTML"
    mod.constants.ChatType.PRIVATE = "private"
    mod.constants.ChatType.GROUP = "group"
    mod.constants.ChatType.SUPERGROUP = "supergroup"
    mod.constants.ChatType.CHANNEL = "channel"
    mod.error.NetworkError = type("NetworkError", (OSError,), {})
    mod.error.TimedOut = type("TimedOut", (OSError,), {})
    mod.error.BadRequest = type("BadRequest", (Exception,), {})

    for name in ("telegram", "telegram.ext", "telegram.constants", "telegram.request"):
        sys.modules.setdefault(name, mod)
    sys.modules.setdefault("telegram.error", mod.error)


_ensure_telegram_mock()

from plugins.platforms.telegram.adapter import TelegramAdapter
from gateway.config import PlatformConfig


def _make_adapter(extra=None):
    config = PlatformConfig(enabled=True, token="test-token", extra=extra or {})
    adapter = TelegramAdapter(config)
    adapter._bot = AsyncMock()
    adapter._bot.username = "testbot"
    adapter._app = MagicMock()
    return adapter


def _make_async_client_mock():
    """Return (AsyncClientFactory, post_mock) for patching ``httpx.AsyncClient``.

    The seam uses ``async with httpx.AsyncClient(timeout=10) as client:`` then
    ``await client.post(...)``, so the factory must behave as an async context
    manager yielding an object with an async ``post``.
    """
    post_mock = AsyncMock()
    response = MagicMock()
    response.raise_for_status = MagicMock()
    post_mock.return_value = response

    client = MagicMock()
    client.post = post_mock
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)

    factory = MagicMock(return_value=client)
    return factory, post_mock


def _make_text_update(text="hello there", chat_id=555, raw=None):
    """Build a minimal DM text-message update for ``_handle_text_message``."""
    raw_dict = raw if raw is not None else {"update_id": 1, "message": {"text": text}}

    message = MagicMock()
    message.text = text
    message.chat = MagicMock()
    message.chat.type = "private"
    message.chat.id = chat_id
    message.message_thread_id = None

    update = MagicMock()
    update.update_id = 1
    update.message = message
    update.effective_message = message
    update.to_dict = MagicMock(return_value=raw_dict)

    context = MagicMock()
    return update, context, message, raw_dict


# ===========================================================================
# _forward_to_matilde_front — direct unit coverage
# ===========================================================================

class TestForwardToMatildeFront:
    @pytest.mark.asyncio
    async def test_flag_off_returns_false_and_does_not_post(self):
        adapter = _make_adapter()
        update, _, _, _ = _make_text_update()

        factory, post_mock = _make_async_client_mock()
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MATILDE_FRONT_FORWARD", None)
            with patch("httpx.AsyncClient", factory):
                forwarded = await adapter._forward_to_matilde_front(update)

        assert forwarded is False
        post_mock.assert_not_called()

    @pytest.mark.asyncio
    async def test_flag_on_posts_raw_update_with_bearer(self):
        adapter = _make_adapter()
        update, _, _, raw_dict = _make_text_update()

        factory, post_mock = _make_async_client_mock()
        with patch.dict(
            os.environ,
            {
                "MATILDE_FRONT_FORWARD": "1",
                "MATILDE_CORE_URL": "http://matilde-core.test",
                "MATILDE_CORE_BEARER": "s3cret",
            },
            clear=False,
        ):
            with patch("httpx.AsyncClient", factory):
                forwarded = await adapter._forward_to_matilde_front(update)

        assert forwarded is True
        post_mock.assert_called_once()
        call_args = post_mock.call_args
        assert call_args[0][0] == "http://matilde-core.test/front/inbound"
        assert call_args[1]["json"] == raw_dict
        assert call_args[1]["headers"]["Authorization"] == "Bearer s3cret"

    @pytest.mark.asyncio
    async def test_flag_on_true_string_variant(self):
        adapter = _make_adapter()
        update, _, _, _ = _make_text_update()

        factory, post_mock = _make_async_client_mock()
        with patch.dict(
            os.environ,
            {"MATILDE_FRONT_FORWARD": "true", "MATILDE_CORE_URL": "http://matilde-core.test"},
            clear=False,
        ):
            with patch("httpx.AsyncClient", factory):
                forwarded = await adapter._forward_to_matilde_front(update)

        assert forwarded is True
        post_mock.assert_called_once()
        # No bearer header when unset.
        assert "Authorization" not in post_mock.call_args[1]["headers"]

    @pytest.mark.asyncio
    async def test_missing_core_url_drops_without_posting(self):
        adapter = _make_adapter()
        update, _, _, _ = _make_text_update()

        factory, post_mock = _make_async_client_mock()
        with patch.dict(os.environ, {"MATILDE_FRONT_FORWARD": "1"}, clear=False):
            os.environ.pop("MATILDE_CORE_URL", None)
            with patch("httpx.AsyncClient", factory):
                forwarded = await adapter._forward_to_matilde_front(update)

        assert forwarded is True
        post_mock.assert_not_called()

    @pytest.mark.asyncio
    async def test_forward_failure_swallowed_not_raised(self):
        adapter = _make_adapter()
        update, _, _, _ = _make_text_update()

        factory, post_mock = _make_async_client_mock()
        post_mock.side_effect = RuntimeError("connection refused")
        with patch.dict(
            os.environ,
            {"MATILDE_FRONT_FORWARD": "1", "MATILDE_CORE_URL": "http://matilde-core.test"},
            clear=False,
        ):
            with patch("httpx.AsyncClient", factory):
                # Must not raise.
                forwarded = await adapter._forward_to_matilde_front(update)

        assert forwarded is True


# ===========================================================================
# _handle_text_message — integration with the forwarding seam
# ===========================================================================

class TestHandleTextMessageForwarding:
    @pytest.mark.asyncio
    async def test_flag_on_swallows_message_agent_not_invoked(self):
        adapter = _make_adapter()
        update, context, _, raw_dict = _make_text_update()

        factory, post_mock = _make_async_client_mock()
        adapter._enqueue_text_event = MagicMock()
        adapter.handle_message = AsyncMock()

        with patch.dict(
            os.environ,
            {"MATILDE_FRONT_FORWARD": "1", "MATILDE_CORE_URL": "http://matilde-core.test"},
            clear=False,
        ):
            with patch("httpx.AsyncClient", factory):
                await adapter._handle_text_message(update, context)

        post_mock.assert_called_once()
        assert post_mock.call_args[1]["json"] == raw_dict
        adapter._enqueue_text_event.assert_not_called()
        adapter.handle_message.assert_not_called()

    @pytest.mark.asyncio
    async def test_flag_off_unchanged_pipeline(self):
        adapter = _make_adapter()
        update, context, _, _ = _make_text_update()

        factory, post_mock = _make_async_client_mock()
        adapter._enqueue_text_event = MagicMock()

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MATILDE_FRONT_FORWARD", None)
            with patch("httpx.AsyncClient", factory):
                await adapter._handle_text_message(update, context)

        post_mock.assert_not_called()
        adapter._enqueue_text_event.assert_called_once()

    @pytest.mark.asyncio
    async def test_command_not_forwarded_when_flag_on(self):
        adapter = _make_adapter()
        update, context, message, _ = _make_text_update(text="/start")

        factory, post_mock = _make_async_client_mock()
        adapter.handle_message = AsyncMock()

        with patch.dict(
            os.environ,
            {"MATILDE_FRONT_FORWARD": "1", "MATILDE_CORE_URL": "http://matilde-core.test"},
            clear=False,
        ):
            with patch("httpx.AsyncClient", factory):
                await adapter._handle_command(update, context)

        # Commands never reach the forwarding seam -- normal pipeline runs.
        post_mock.assert_not_called()
        adapter.handle_message.assert_called_once()

    @pytest.mark.asyncio
    async def test_forward_failure_still_swallows_and_does_not_crash(self):
        adapter = _make_adapter()
        update, context, _, _ = _make_text_update()

        factory, post_mock = _make_async_client_mock()
        post_mock.side_effect = RuntimeError("connection refused")
        adapter._enqueue_text_event = MagicMock()
        adapter.handle_message = AsyncMock()

        with patch.dict(
            os.environ,
            {"MATILDE_FRONT_FORWARD": "1", "MATILDE_CORE_URL": "http://matilde-core.test"},
            clear=False,
        ):
            with patch("httpx.AsyncClient", factory):
                # Must not raise.
                await adapter._handle_text_message(update, context)

        adapter._enqueue_text_event.assert_not_called()
        adapter.handle_message.assert_not_called()
