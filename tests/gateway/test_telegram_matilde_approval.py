"""Tests for the stateless Matilde Telegram approval seam.

Mirrors tests/gateway/test_telegram_approval_buttons.py: the ``telegram``
module is mocked at import so ``TelegramAdapter`` can be constructed with a
mocked bot. These tests cover ``send_matilde_approval`` (button rendering) and
the ``matilde:`` branch of ``_handle_callback_query`` (HTTP round-trip to the
external Matilde callback URL — the agent LLM is not in this loop).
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

from gateway.platforms.telegram import TelegramAdapter
from gateway.config import PlatformConfig


def _make_adapter(extra=None):
    config = PlatformConfig(enabled=True, token="test-token", extra=extra or {})
    adapter = TelegramAdapter(config)
    adapter._bot = AsyncMock()
    adapter._app = MagicMock()
    return adapter


# The gateway conftest installs a MagicMock ``telegram`` package, so the real
# InlineKeyboardMarkup is unavailable and its mock isn't introspectable. Patch
# in tiny real stand-ins so the rendered keyboard can be asserted on.
class _FakeButton:
    def __init__(self, text=None, callback_data=None):
        self.text = text
        self.callback_data = callback_data


class _FakeMarkup:
    def __init__(self, inline_keyboard):
        self.inline_keyboard = inline_keyboard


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


def _make_callback_query(data, chat_id=12345, message_id=777, callback_id="cb-1"):
    query = AsyncMock()
    query.data = data
    query.id = callback_id
    query.message = MagicMock()
    query.message.chat_id = chat_id
    query.message.message_id = message_id
    query.from_user = MagicMock()
    query.from_user.id = "12345"
    query.from_user.first_name = "Norbert"
    query.answer = AsyncMock()
    query.edit_message_text = AsyncMock()

    update = MagicMock()
    update.callback_query = query
    context = MagicMock()
    return update, context, query


# ===========================================================================
# send_matilde_approval — inline keyboard buttons
# ===========================================================================

class TestSendMatildeApproval:
    @pytest.mark.asyncio
    async def test_default_options_callback_data(self):
        adapter = _make_adapter()
        mock_msg = MagicMock()
        mock_msg.message_id = 42
        adapter._bot.send_message = AsyncMock(return_value=mock_msg)

        with patch("gateway.platforms.telegram.InlineKeyboardButton", _FakeButton), \
                patch("gateway.platforms.telegram.InlineKeyboardMarkup", _FakeMarkup):
            result = await adapter.send_matilde_approval(
                chat_id="12345", corrToken="abc123",
            )

        assert result.success is True
        assert result.message_id == "42"

        kwargs = adapter._bot.send_message.call_args[1]
        assert kwargs["chat_id"] == 12345
        markup = kwargs["reply_markup"]
        flat = [btn for row in markup.inline_keyboard for btn in row]
        cb = [b.callback_data for b in flat]
        assert cb == ["matilde:abc123:approve", "matilde:abc123:reject"]

    @pytest.mark.asyncio
    async def test_custom_options(self):
        adapter = _make_adapter()
        mock_msg = MagicMock()
        mock_msg.message_id = 9
        adapter._bot.send_message = AsyncMock(return_value=mock_msg)

        with patch("gateway.platforms.telegram.InlineKeyboardButton", _FakeButton), \
                patch("gateway.platforms.telegram.InlineKeyboardMarkup", _FakeMarkup):
            await adapter.send_matilde_approval(
                chat_id="12345", corrToken="tok", options=["yes", "no", "maybe"],
            )

        kwargs = adapter._bot.send_message.call_args[1]
        flat = [btn for row in kwargs["reply_markup"].inline_keyboard for btn in row]
        cb = [b.callback_data for b in flat]
        assert cb == ["matilde:tok:yes", "matilde:tok:no", "matilde:tok:maybe"]

    @pytest.mark.asyncio
    async def test_not_connected(self):
        adapter = _make_adapter()
        adapter._bot = None
        result = await adapter.send_matilde_approval(chat_id="12345", corrToken="x")
        assert result.success is False


# ===========================================================================
# _handle_callback_query — matilde: branch
# ===========================================================================

class TestMatildeCallback:
    @pytest.mark.asyncio
    async def test_posts_decision_payload(self):
        adapter = _make_adapter()
        update, context, query = _make_callback_query(
            "matilde:corr-9:approve", chat_id=12345, message_id=777, callback_id="cb-1",
        )

        factory, post_mock = _make_async_client_mock()
        env = {"MATILDE_CALLBACK_URL": "http://matilde.test/callback"}
        env.pop("MATILDE_CALLBACK_TOKEN", None)
        with patch.dict(os.environ, env, clear=False):
            os.environ.pop("MATILDE_CALLBACK_TOKEN", None)
            with patch("httpx.AsyncClient", factory):
                await adapter._handle_callback_query(update, context)

        post_mock.assert_called_once()
        call_args = post_mock.call_args
        assert call_args[0][0] == "http://matilde.test/callback"
        payload = call_args[1]["json"]
        assert payload == {
            "corrToken": "corr-9",
            "decision": "approve",
            "channelRef": "telegram:12345",
            "messageId": 777,
            "callbackId": "cb-1",
        }
        # No bearer header when token unset.
        assert "Authorization" not in call_args[1]["headers"]
        # Acked the click.
        query.answer.assert_called_once()

    @pytest.mark.asyncio
    async def test_bearer_header_when_token_set(self):
        adapter = _make_adapter()
        update, context, query = _make_callback_query("matilde:corr-9:reject")

        factory, post_mock = _make_async_client_mock()
        with patch.dict(
            os.environ,
            {
                "MATILDE_CALLBACK_URL": "http://matilde.test/callback",
                "MATILDE_CALLBACK_TOKEN": "s3cret",
            },
            clear=False,
        ):
            with patch("httpx.AsyncClient", factory):
                await adapter._handle_callback_query(update, context)

        headers = post_mock.call_args[1]["headers"]
        assert headers["Authorization"] == "Bearer s3cret"

    @pytest.mark.asyncio
    async def test_clears_keyboard(self):
        adapter = _make_adapter()
        update, context, query = _make_callback_query("matilde:corr-9:approve")

        factory, _ = _make_async_client_mock()
        with patch.dict(
            os.environ, {"MATILDE_CALLBACK_URL": "http://matilde.test/callback"}, clear=False
        ):
            with patch("httpx.AsyncClient", factory):
                await adapter._handle_callback_query(update, context)

        query.edit_message_text.assert_called_once()
        assert query.edit_message_text.call_args[1]["reply_markup"] is None

    @pytest.mark.asyncio
    async def test_http_error_does_not_crash(self):
        adapter = _make_adapter()
        update, context, query = _make_callback_query("matilde:corr-9:approve")

        factory, post_mock = _make_async_client_mock()
        post_mock.side_effect = RuntimeError("connection refused")

        with patch.dict(
            os.environ, {"MATILDE_CALLBACK_URL": "http://matilde.test/callback"}, clear=False
        ):
            with patch("httpx.AsyncClient", factory):
                # Must not raise.
                await adapter._handle_callback_query(update, context)

        # Still acked and still cleared the keyboard despite the failure.
        query.answer.assert_called_once()
        query.edit_message_text.assert_called_once()
        assert query.edit_message_text.call_args[1]["reply_markup"] is None
