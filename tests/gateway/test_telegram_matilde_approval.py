"""Tests for the stateless Matilde Telegram approval seam.

Mirrors tests/gateway/test_telegram_approval_buttons.py: the ``telegram``
module is mocked at import so ``TelegramAdapter`` can be constructed with a
mocked bot. These tests cover ``send_matilde_approval`` (button rendering) and
the ``matilde:`` branch of ``_handle_callback_query`` (HTTP round-trip to the
external Matilde callback URL — the agent LLM is not in this loop).
"""

import json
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
from gateway.matilde_callback import submit_matilde_callback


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


def _make_async_client_mock(*, status_code=200, body=None):
    """Return (AsyncClientFactory, post_mock) for patching ``httpx.AsyncClient``.

    The seam uses ``async with httpx.AsyncClient(timeout=10) as client:`` then
    ``await client.post(...)``, so the factory must behave as an async context
    manager yielding an object with an async ``post``.
    """
    post_mock = AsyncMock()
    response = MagicMock()
    response.status_code = status_code
    response.json.return_value = body or {"ok": True, "outcome": "signalled"}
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


class _Response:
    def __init__(self, status_code=200, body=None, json_error=None):
        self.status_code = status_code
        self._body = body
        self._json_error = json_error

    def json(self):
        if self._json_error is not None:
            raise self._json_error
        return self._body


class _SequenceClient:
    def __init__(self, responses, requests):
        self._responses = iter(responses)
        self._requests = requests

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return False

    async def post(self, url, *, content, headers):
        self._requests.append((url, headers, content))
        response = next(self._responses)
        if isinstance(response, BaseException):
            raise response
        return response


def _sequence_client_factory(responses, requests):
    response_iterator = iter(responses)
    return lambda **_kwargs: _SequenceClient(response_iterator, requests)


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

        with patch("plugins.platforms.telegram.adapter.InlineKeyboardButton", _FakeButton), \
                patch("plugins.platforms.telegram.adapter.InlineKeyboardMarkup", _FakeMarkup):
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

        with patch("plugins.platforms.telegram.adapter.InlineKeyboardButton", _FakeButton), \
                patch("plugins.platforms.telegram.adapter.InlineKeyboardMarkup", _FakeMarkup):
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
        assert call_args[1]["headers"]["Content-Type"] == "application/json"
        payload = json.loads(call_args[1]["content"])
        assert payload == {
            "corrToken": "corr-9",
            "decision": "approve",
            "channelRef": "telegram:12345",
            "messageId": 777,
            "callbackId": "cb-1",
            "senderRef": "12345",
        }
        # No bearer header when token unset.
        assert "Authorization" not in call_args[1]["headers"]
        # Acked the click.
        query.answer.assert_called_once()

    @pytest.mark.asyncio
    async def test_missing_authenticated_sender_fails_closed(self):
        adapter = _make_adapter()
        update, context, query = _make_callback_query("matilde:corr-9:approve")
        query.from_user = None
        factory, post_mock = _make_async_client_mock()

        with patch.dict(
            os.environ, {"MATILDE_CALLBACK_URL": "http://matilde.test/callback"}, clear=False
        ):
            with patch("httpx.AsyncClient", factory):
                await adapter._handle_callback_query(update, context)

        post_mock.assert_not_called()
        query.edit_message_text.assert_not_called()
        query.answer.assert_awaited_once_with(
            text="This action could not be verified."
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("sender_id", [0, -1, "", "not-a-telegram-id", True])
    async def test_invalid_authenticated_sender_fails_closed(self, sender_id):
        adapter = _make_adapter()
        update, context, query = _make_callback_query("matilde:corr-9:approve")
        query.from_user.id = sender_id
        factory, post_mock = _make_async_client_mock()

        with patch.dict(
            os.environ, {"MATILDE_CALLBACK_URL": "http://matilde.test/callback"}, clear=False
        ):
            with patch("httpx.AsyncClient", factory):
                await adapter._handle_callback_query(update, context)

        post_mock.assert_not_called()
        query.edit_message_text.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("sender_id", "should_post"),
        [
            (1, True),
            (9_223_372_036_854_775_807, True),
            ("9223372036854775807", True),
            (9_223_372_036_854_775_808, False),
            ("9223372036854775808", False),
            ("00123", False),
            (True, False),
            (0, False),
            (-1, False),
            ("", False),
            (" 123", False),
            ("123 ", False),
            ("+123", False),
            ("12.3", False),
            (123.0, False),
            ("not-a-telegram-id", False),
        ],
    )
    async def test_sender_boundaries_fail_closed_before_http(
        self, sender_id, should_post
    ):
        adapter = _make_adapter()
        update, context, query = _make_callback_query("matilde:corr-9:approve")
        query.from_user.id = sender_id
        factory, post_mock = _make_async_client_mock()

        with patch.dict(
            os.environ, {"MATILDE_CALLBACK_URL": "http://matilde.test/callback"}, clear=False
        ):
            with patch("httpx.AsyncClient", factory):
                await adapter._handle_callback_query(update, context)

        if not should_post:
            post_mock.assert_not_called()
            query.edit_message_text.assert_not_called()
            return

        post_mock.assert_called_once()
        payload = json.loads(post_mock.call_args[1]["content"])
        assert payload["senderRef"] == str(sender_id)
        query.edit_message_text.assert_awaited_once()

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
    @pytest.mark.parametrize("outcome", ["signalled", "already_resolved"])
    async def test_clears_keyboard_only_for_resolving_outcomes(self, outcome):
        adapter = _make_adapter()
        update, context, query = _make_callback_query("matilde:corr-9:approve")

        factory, _ = _make_async_client_mock(body={"ok": True, "outcome": outcome})
        with patch.dict(
            os.environ, {"MATILDE_CALLBACK_URL": "http://matilde.test/callback"}, clear=False
        ):
            with patch("httpx.AsyncClient", factory):
                await adapter._handle_callback_query(update, context)

        query.edit_message_text.assert_called_once()
        assert query.edit_message_text.call_args[1]["reply_markup"] is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "outcome",
        ["wrong_sender", "wrong_channel", "stale_round", "expired"],
    )
    async def test_handled_terminal_outcome_retains_keyboard(self, outcome):
        adapter = _make_adapter()
        update, context, query = _make_callback_query("matilde:corr-9:approve")
        factory, post_mock = _make_async_client_mock(
            body={"ok": True, "outcome": outcome}
        )

        with patch.dict(
            os.environ, {"MATILDE_CALLBACK_URL": "http://matilde.test/callback"}, clear=False
        ):
            with patch("httpx.AsyncClient", factory):
                await adapter._handle_callback_query(update, context)

        post_mock.assert_called_once()
        query.answer.assert_called_once()
        query.edit_message_text.assert_not_called()

    @pytest.mark.asyncio
    async def test_failed_callback_retains_keyboard_and_schedules_retry(self):
        adapter = _make_adapter()
        update, context, query = _make_callback_query("matilde:corr-9:approve")

        factory, post_mock = _make_async_client_mock()
        post_mock.side_effect = RuntimeError("connection refused")

        scheduled = []
        with patch.dict(
            os.environ, {"MATILDE_CALLBACK_URL": "http://matilde.test/callback"}, clear=False
        ):
            with patch("httpx.AsyncClient", factory), \
                    patch("gateway.matilde_callback._default_schedule_retry", \
                          lambda delay, retry: scheduled.append((delay, retry))):
                # Must not raise.
                await adapter._handle_callback_query(update, context)

        query.answer.assert_called_once()
        query.edit_message_text.assert_not_called()
        assert len(scheduled) == 1
        assert scheduled[0][0] >= 31

    @pytest.mark.asyncio
    async def test_retry_reuses_identical_body_after_claim_lease(self):
        requests = []
        responses = [
            _Response(status_code=503, body={"error": "retry later"}),
            _Response(status_code=200, body={"ok": True, "outcome": "signalled"}),
        ]
        scheduled = []
        events = []
        clear_keyboard = AsyncMock()

        result = await submit_matilde_callback(
            callback_url="http://matilde.test/callback",
            callback_token="bearer-value-must-not-be-logged",
            corr_token="corr-secret-must-not-be-logged",
            decision="approve",
            chat_id=12345,
            message_id=777,
            callback_id="cb-1",
            sender_id=882646441,
            client_factory=_sequence_client_factory(responses, requests),
            schedule_retry=lambda delay, retry: scheduled.append((delay, retry)),
            emit_event=lambda name, fields: events.append((name, fields)),
            on_retry_resolved=clear_keyboard,
        )

        assert result.retry_scheduled is True
        assert result.outcome is None
        assert scheduled and scheduled[0][0] >= 31
        assert len(requests) == 1
        await scheduled[0][1]()

        assert len(requests) == 2
        assert requests[0] == requests[1]
        assert requests[0][0] == "http://matilde.test/callback"
        assert requests[0][1] == {
            "Content-Type": "application/json",
            "Authorization": "Bearer bearer-value-must-not-be-logged",
        }
        assert json.loads(requests[0][2]) == {
            "callbackId": "cb-1",
            "channelRef": "telegram:12345",
            "corrToken": "corr-secret-must-not-be-logged",
            "decision": "approve",
            "messageId": 777,
            "senderRef": "882646441",
        }
        clear_keyboard.assert_awaited_once_with("signalled")
        assert [event[0] for event in events] == [
            "callback.retry_scheduled",
            "callback.retry_succeeded",
        ]
        assert "bearer-value-must-not-be-logged" not in str(events)
        assert "corr-secret-must-not-be-logged" not in str(events)
        assert "Authorization" not in str(events)

    @pytest.mark.asyncio
    async def test_retry_exhaustion_retains_keyboard_and_emits_sanitized_event(self):
        requests = []
        scheduled = []
        events = []
        clear_keyboard = AsyncMock()

        result = await submit_matilde_callback(
            callback_url="http://matilde.test/callback",
            callback_token="top-secret",
            corr_token="corr-secret",
            decision="approve",
            chat_id=12345,
            message_id=777,
            callback_id="cb-1",
            sender_id=882646441,
            client_factory=_sequence_client_factory(
                [RuntimeError("connection refused"), _Response(status_code=500)],
                requests,
            ),
            schedule_retry=lambda delay, retry: scheduled.append((delay, retry)),
            emit_event=lambda name, fields: events.append((name, fields)),
            on_retry_resolved=clear_keyboard,
        )

        assert result.retry_scheduled is True
        assert len(scheduled) == 1
        await scheduled[0][1]()

        assert len(requests) == 2
        clear_keyboard.assert_not_awaited()
        assert [event[0] for event in events] == [
            "callback.retry_scheduled",
            "callback.retry_exhausted",
        ]
        assert "top-secret" not in str(events)
        assert "corr-secret" not in str(events)
