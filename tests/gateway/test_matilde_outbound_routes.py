"""Tests for the Matilde outbound transport routes (bead MATILDE-x9k).

Covers POST /matilde/message, /matilde/message/edit, /matilde/typing,
/matilde/react. Mirrors test_matilde_approval_route.py exactly in style:
TestServer/TestClient, adapter mocked via _resolve_live_adapter.

Also covers the four new TelegramAdapter methods via adapter-level tests
mirroring test_telegram_matilde_approval.py (mock self._bot).
"""

import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

_repo = str(Path(__file__).resolve().parents[2])
if _repo not in sys.path:
    sys.path.insert(0, _repo)

from gateway.config import PlatformConfig
from gateway.platforms.api_server import (
    APIServerAdapter,
    cors_middleware,
    security_headers_middleware,
)
from gateway.platforms.base import SendResult


# ---------------------------------------------------------------------------
# Helpers — route-level
# ---------------------------------------------------------------------------


def _make_adapter(api_key: str = "") -> APIServerAdapter:
    extra = {}
    if api_key:
        extra["key"] = api_key
    config = PlatformConfig(enabled=True, extra=extra)
    return APIServerAdapter(config)


def _create_app(adapter: APIServerAdapter) -> web.Application:
    mws = [mw for mw in (cors_middleware, security_headers_middleware) if mw is not None]
    app = web.Application(middlewares=mws)
    app["api_server_adapter"] = adapter
    app.router.add_post("/matilde/message", adapter._handle_matilde_message)
    app.router.add_post("/matilde/message/edit", adapter._handle_matilde_message_edit)
    app.router.add_post("/matilde/typing", adapter._handle_matilde_typing)
    app.router.add_post("/matilde/react", adapter._handle_matilde_react)
    return app


def _mock_tg(message_id="99"):
    tg = MagicMock()
    tg.send_matilde_text = AsyncMock(return_value=SendResult(success=True, message_id=message_id))
    tg.edit_matilde_message = AsyncMock(return_value=SendResult(success=True, message_id=message_id))
    tg.send_matilde_typing = AsyncMock(return_value=SendResult(success=True))
    tg.react_matilde = AsyncMock(return_value=SendResult(success=True))
    return tg


# ---------------------------------------------------------------------------
# POST /matilde/message
# ---------------------------------------------------------------------------


class TestMatildeMessage:
    @pytest.mark.asyncio
    async def test_valid_post_returns_message_id(self):
        adapter = _make_adapter()
        tg = _mock_tg("55")
        adapter._resolve_live_adapter = MagicMock(return_value=tg)

        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/matilde/message",
                json={"channelRef": "telegram:123", "text": "Hello saga"},
            )
            assert resp.status == 200
            payload = await resp.json()
            assert payload == {"success": True, "messageId": "55"}

        tg.send_matilde_text.assert_awaited_once_with(chat_id="123", text="Hello saga")

    @pytest.mark.asyncio
    async def test_missing_text_is_400(self):
        adapter = _make_adapter()
        adapter._resolve_live_adapter = MagicMock(return_value=_mock_tg())
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post("/matilde/message", json={"channelRef": "telegram:1"})
            assert resp.status == 400

    @pytest.mark.asyncio
    async def test_missing_channel_is_400(self):
        adapter = _make_adapter()
        adapter._resolve_live_adapter = MagicMock(return_value=_mock_tg())
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post("/matilde/message", json={"text": "hi"})
            assert resp.status == 400

    @pytest.mark.asyncio
    async def test_no_live_adapter_is_502(self):
        adapter = _make_adapter()
        adapter._resolve_live_adapter = MagicMock(return_value=None)
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/matilde/message",
                json={"channelRef": "telegram:1", "text": "hi"},
            )
            assert resp.status == 502

    @pytest.mark.asyncio
    async def test_send_failure_is_502(self):
        adapter = _make_adapter()
        tg = MagicMock()
        tg.send_matilde_text = AsyncMock(return_value=SendResult(success=False, error="nope"))
        adapter._resolve_live_adapter = MagicMock(return_value=tg)
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/matilde/message",
                json={"channelRef": "telegram:1", "text": "hi"},
            )
            assert resp.status == 502
            body = await resp.json()
            assert body["error"] == "nope"

    @pytest.mark.asyncio
    async def test_auth_required_when_key_set(self):
        adapter = _make_adapter(api_key="sk")
        tg = _mock_tg()
        adapter._resolve_live_adapter = MagicMock(return_value=tg)
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/matilde/message", json={"channelRef": "telegram:1", "text": "hi"}
            )
            assert resp.status == 401
            tg.send_matilde_text.assert_not_awaited()

            resp = await cli.post(
                "/matilde/message",
                json={"channelRef": "telegram:1", "text": "hi"},
                headers={"Authorization": "Bearer sk"},
            )
            assert resp.status == 200


# ---------------------------------------------------------------------------
# POST /matilde/message/edit
# ---------------------------------------------------------------------------


class TestMatildeMessageEdit:
    @pytest.mark.asyncio
    async def test_valid_post_calls_edit_and_returns_message_id(self):
        adapter = _make_adapter()
        tg = _mock_tg("77")
        adapter._resolve_live_adapter = MagicMock(return_value=tg)
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/matilde/message/edit",
                json={
                    "channelRef": "telegram:123",
                    "messageId": "77",
                    "text": "Updated",
                    "clearButtons": True,
                },
            )
            assert resp.status == 200
            payload = await resp.json()
            assert payload["success"] is True
            assert payload["messageId"] == "77"

        tg.edit_matilde_message.assert_awaited_once_with(
            chat_id="123",
            message_id="77",
            text="Updated",
            clear_buttons=True,
        )

    @pytest.mark.asyncio
    async def test_missing_message_id_is_400(self):
        adapter = _make_adapter()
        adapter._resolve_live_adapter = MagicMock(return_value=_mock_tg())
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/matilde/message/edit",
                json={"channelRef": "telegram:1", "text": "x"},
            )
            assert resp.status == 400

    @pytest.mark.asyncio
    async def test_missing_text_is_400(self):
        adapter = _make_adapter()
        adapter._resolve_live_adapter = MagicMock(return_value=_mock_tg())
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/matilde/message/edit",
                json={"channelRef": "telegram:1", "messageId": "5"},
            )
            assert resp.status == 400

    @pytest.mark.asyncio
    async def test_missing_channel_is_400(self):
        adapter = _make_adapter()
        adapter._resolve_live_adapter = MagicMock(return_value=_mock_tg())
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/matilde/message/edit", json={"messageId": "5", "text": "x"}
            )
            assert resp.status == 400

    @pytest.mark.asyncio
    async def test_no_live_adapter_is_502(self):
        adapter = _make_adapter()
        adapter._resolve_live_adapter = MagicMock(return_value=None)
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/matilde/message/edit",
                json={"channelRef": "telegram:1", "messageId": "5", "text": "x"},
            )
            assert resp.status == 502

    @pytest.mark.asyncio
    async def test_send_failure_is_502(self):
        adapter = _make_adapter()
        tg = MagicMock()
        tg.edit_matilde_message = AsyncMock(
            return_value=SendResult(success=False, error="msg gone")
        )
        adapter._resolve_live_adapter = MagicMock(return_value=tg)
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/matilde/message/edit",
                json={"channelRef": "telegram:1", "messageId": "5", "text": "x"},
            )
            assert resp.status == 502
            assert (await resp.json())["error"] == "msg gone"

    @pytest.mark.asyncio
    async def test_auth_required_when_key_set(self):
        adapter = _make_adapter(api_key="sk")
        tg = _mock_tg()
        adapter._resolve_live_adapter = MagicMock(return_value=tg)
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/matilde/message/edit",
                json={"channelRef": "telegram:1", "messageId": "5", "text": "x"},
            )
            assert resp.status == 401


# ---------------------------------------------------------------------------
# POST /matilde/typing
# ---------------------------------------------------------------------------


class TestMatildeTyping:
    @pytest.mark.asyncio
    async def test_valid_post_returns_success(self):
        adapter = _make_adapter()
        tg = _mock_tg()
        adapter._resolve_live_adapter = MagicMock(return_value=tg)
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/matilde/typing",
                json={"channelRef": "telegram:123", "action": "typing"},
            )
            assert resp.status == 200
            assert (await resp.json()) == {"success": True}

        tg.send_matilde_typing.assert_awaited_once_with(chat_id="123", action="typing")

    @pytest.mark.asyncio
    async def test_missing_channel_is_400(self):
        adapter = _make_adapter()
        adapter._resolve_live_adapter = MagicMock(return_value=_mock_tg())
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post("/matilde/typing", json={"action": "typing"})
            assert resp.status == 400

    @pytest.mark.asyncio
    async def test_no_live_adapter_is_502(self):
        adapter = _make_adapter()
        adapter._resolve_live_adapter = MagicMock(return_value=None)
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/matilde/typing", json={"channelRef": "telegram:1", "action": "typing"}
            )
            assert resp.status == 502

    @pytest.mark.asyncio
    async def test_auth_required_when_key_set(self):
        adapter = _make_adapter(api_key="sk")
        tg = _mock_tg()
        adapter._resolve_live_adapter = MagicMock(return_value=tg)
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/matilde/typing",
                json={"channelRef": "telegram:1", "action": "typing"},
            )
            assert resp.status == 401


# ---------------------------------------------------------------------------
# POST /matilde/react
# ---------------------------------------------------------------------------


class TestMatildeReact:
    @pytest.mark.asyncio
    async def test_valid_post_returns_success(self):
        adapter = _make_adapter()
        tg = _mock_tg()
        adapter._resolve_live_adapter = MagicMock(return_value=tg)
        app = _create_app(adapter)
        reaction = [{"type": "emoji", "emoji": "\U0001f44d"}]
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/matilde/react",
                json={
                    "channelRef": "telegram:123",
                    "messageId": "42",
                    "reaction": reaction,
                },
            )
            assert resp.status == 200
            assert (await resp.json()) == {"success": True}

        tg.react_matilde.assert_awaited_once_with(
            chat_id="123", message_id="42", reaction=reaction
        )

    @pytest.mark.asyncio
    async def test_missing_message_id_is_400(self):
        adapter = _make_adapter()
        adapter._resolve_live_adapter = MagicMock(return_value=_mock_tg())
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/matilde/react",
                json={"channelRef": "telegram:1", "reaction": [{"type": "emoji", "emoji": "👍"}]},
            )
            assert resp.status == 400

    @pytest.mark.asyncio
    async def test_missing_reaction_is_400(self):
        adapter = _make_adapter()
        adapter._resolve_live_adapter = MagicMock(return_value=_mock_tg())
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/matilde/react",
                json={"channelRef": "telegram:1", "messageId": "5"},
            )
            assert resp.status == 400

    @pytest.mark.asyncio
    async def test_missing_channel_is_400(self):
        adapter = _make_adapter()
        adapter._resolve_live_adapter = MagicMock(return_value=_mock_tg())
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/matilde/react",
                json={"messageId": "5", "reaction": [{"type": "emoji", "emoji": "👍"}]},
            )
            assert resp.status == 400

    @pytest.mark.asyncio
    async def test_no_live_adapter_is_502(self):
        adapter = _make_adapter()
        adapter._resolve_live_adapter = MagicMock(return_value=None)
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/matilde/react",
                json={
                    "channelRef": "telegram:1",
                    "messageId": "5",
                    "reaction": [{"type": "emoji", "emoji": "👍"}],
                },
            )
            assert resp.status == 502

    @pytest.mark.asyncio
    async def test_auth_required_when_key_set(self):
        adapter = _make_adapter(api_key="sk")
        tg = _mock_tg()
        adapter._resolve_live_adapter = MagicMock(return_value=tg)
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/matilde/react",
                json={
                    "channelRef": "telegram:1",
                    "messageId": "5",
                    "reaction": [{"type": "emoji", "emoji": "👍"}],
                },
            )
            assert resp.status == 401


# ---------------------------------------------------------------------------
# Adapter-level tests (mirror test_telegram_matilde_approval.py)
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

from plugins.platforms.telegram.adapter import TelegramAdapter  # noqa: E402


def _make_tg_adapter():
    config = PlatformConfig(enabled=True, token="test-token", extra={})
    adapter = TelegramAdapter(config)
    adapter._bot = AsyncMock()
    adapter._app = MagicMock()
    return adapter


class TestSendMatildeText:
    @pytest.mark.asyncio
    async def test_calls_send_message_and_returns_message_id(self):
        adapter = _make_tg_adapter()
        mock_msg = MagicMock()
        mock_msg.message_id = 77
        adapter._bot.send_message = AsyncMock(return_value=mock_msg)
        # _send_message_with_thread_fallback delegates to send_message
        adapter._send_message_with_thread_fallback = AsyncMock(return_value=mock_msg)

        result = await adapter.send_matilde_text(chat_id="123", text="Hello")
        assert result.success is True
        assert result.message_id == "77"

    @pytest.mark.asyncio
    async def test_not_connected_returns_failure(self):
        adapter = _make_tg_adapter()
        adapter._bot = None
        result = await adapter.send_matilde_text(chat_id="123", text="Hello")
        assert result.success is False

    @pytest.mark.asyncio
    async def test_send_error_returns_failure(self):
        adapter = _make_tg_adapter()
        adapter._send_message_with_thread_fallback = AsyncMock(side_effect=RuntimeError("boom"))
        result = await adapter.send_matilde_text(chat_id="123", text="Hello")
        assert result.success is False
        assert "boom" in result.error


class TestEditMatildeMessage:
    @pytest.mark.asyncio
    async def test_calls_edit_message_text_with_reply_markup_none(self):
        adapter = _make_tg_adapter()
        mock_msg = MagicMock()
        mock_msg.message_id = 42
        adapter._bot.edit_message_text = AsyncMock(return_value=mock_msg)

        result = await adapter.edit_matilde_message(
            chat_id="123", message_id="42", text="Updated", clear_buttons=True
        )
        assert result.success is True
        assert result.message_id == "42"
        kwargs = adapter._bot.edit_message_text.call_args[1]
        assert kwargs["chat_id"] == 123
        assert kwargs["message_id"] == 42
        assert kwargs["reply_markup"] is None

    @pytest.mark.asyncio
    async def test_not_connected_returns_failure(self):
        adapter = _make_tg_adapter()
        adapter._bot = None
        result = await adapter.edit_matilde_message(
            chat_id="1", message_id="1", text="x"
        )
        assert result.success is False

    @pytest.mark.asyncio
    async def test_edit_error_returns_failure(self):
        adapter = _make_tg_adapter()
        adapter._bot.edit_message_text = AsyncMock(side_effect=RuntimeError("gone"))
        result = await adapter.edit_matilde_message(
            chat_id="1", message_id="1", text="x"
        )
        assert result.success is False
        assert "gone" in result.error


class TestSendMatildeTyping:
    @pytest.mark.asyncio
    async def test_calls_send_chat_action(self):
        adapter = _make_tg_adapter()
        adapter._bot.send_chat_action = AsyncMock()

        result = await adapter.send_matilde_typing(chat_id="123", action="typing")
        assert result.success is True
        adapter._bot.send_chat_action.assert_awaited_once_with(
            chat_id=123, action="typing"
        )

    @pytest.mark.asyncio
    async def test_not_connected_returns_failure(self):
        adapter = _make_tg_adapter()
        adapter._bot = None
        result = await adapter.send_matilde_typing(chat_id="1")
        assert result.success is False

    @pytest.mark.asyncio
    async def test_error_swallowed_returns_false(self):
        adapter = _make_tg_adapter()
        adapter._bot.send_chat_action = AsyncMock(side_effect=RuntimeError("network"))
        result = await adapter.send_matilde_typing(chat_id="1")
        assert result.success is False


class TestReactMatilde:
    @pytest.mark.asyncio
    async def test_calls_set_message_reaction(self):
        adapter = _make_tg_adapter()
        adapter._bot.set_message_reaction = AsyncMock()
        reaction = [{"type": "emoji", "emoji": "\U0001f44d"}]

        result = await adapter.react_matilde(
            chat_id="123", message_id="42", reaction=reaction
        )
        assert result.success is True
        adapter._bot.set_message_reaction.assert_awaited_once_with(
            chat_id=123, message_id=42, reaction=reaction
        )

    @pytest.mark.asyncio
    async def test_not_connected_returns_failure(self):
        adapter = _make_tg_adapter()
        adapter._bot = None
        result = await adapter.react_matilde(chat_id="1", message_id="1", reaction=[])
        assert result.success is False

    @pytest.mark.asyncio
    async def test_error_swallowed_returns_false(self):
        adapter = _make_tg_adapter()
        adapter._bot.set_message_reaction = AsyncMock(side_effect=RuntimeError("bad"))
        result = await adapter.react_matilde(chat_id="1", message_id="1", reaction=[])
        assert result.success is False
