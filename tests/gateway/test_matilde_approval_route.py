"""Tests for the Matilde approval seam route: POST /matilde/approval.

This route is the inbound trigger for the buttoned-approval send added by the
spike (``TelegramAdapter.send_matilde_approval``). matilde-core (bead
MATILDE-wbk) POSTs a correlation token + target chat, and the fork renders a
stateless approval prompt on the live Telegram adapter.

These tests double as rebase guards: they mirror the aiohttp TestServer style
of ``tests/gateway/test_api_server_runs.py`` and assert the request/response
contract MATILDE-wbk depends on.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import (
    APIServerAdapter,
    cors_middleware,
    security_headers_middleware,
)
from gateway.platforms.base import SendResult


# ---------------------------------------------------------------------------
# Helpers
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
    app.router.add_post("/matilde/approval", adapter._handle_matilde_approval)
    return app


def _mock_telegram_adapter(message_id: str = "42") -> MagicMock:
    """A stand-in Telegram adapter whose send_matilde_approval succeeds."""
    tg = MagicMock()
    tg.send_matilde_approval = AsyncMock(
        return_value=SendResult(success=True, message_id=message_id)
    )
    return tg


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_post_renders_approval_and_returns_message_id():
    adapter = _make_adapter()
    tg = _mock_telegram_adapter("42")
    adapter._resolve_live_adapter = MagicMock(return_value=tg)

    app = _create_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post(
            "/matilde/approval",
            json={
                "channelRef": "telegram:999",
                "corrToken": "tok-1",
                "options": ["approve", "reject"],
                "message": "Approve?",
            },
        )
        assert resp.status == 200
        payload = await resp.json()
        assert payload == {"success": True, "messageId": "42"}

    tg.send_matilde_approval.assert_awaited_once_with(
        chat_id="999",
        corrToken="tok-1",
        options=["approve", "reject"],
        message="Approve?",
    )


@pytest.mark.asyncio
async def test_chat_id_field_is_accepted():
    adapter = _make_adapter()
    tg = _mock_telegram_adapter("7")
    adapter._resolve_live_adapter = MagicMock(return_value=tg)

    app = _create_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post(
            "/matilde/approval",
            json={"chatId": "555", "corrToken": "tok-2"},
        )
        assert resp.status == 200
        assert (await resp.json())["messageId"] == "7"

    # Defaults: no options forwarded (adapter supplies approve/reject), default
    # message text.
    tg.send_matilde_approval.assert_awaited_once_with(
        chat_id="555",
        corrToken="tok-2",
        options=None,
        message="Awaiting approval...",
    )


@pytest.mark.asyncio
async def test_missing_corr_token_is_400():
    adapter = _make_adapter()
    adapter._resolve_live_adapter = MagicMock(return_value=_mock_telegram_adapter())

    app = _create_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post("/matilde/approval", json={"channelRef": "telegram:1"})
        assert resp.status == 400
        assert (await resp.json())["success"] is False


@pytest.mark.asyncio
async def test_missing_chat_is_400():
    adapter = _make_adapter()
    adapter._resolve_live_adapter = MagicMock(return_value=_mock_telegram_adapter())

    app = _create_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post("/matilde/approval", json={"corrToken": "tok-1"})
        assert resp.status == 400


@pytest.mark.asyncio
async def test_no_live_adapter_is_502():
    adapter = _make_adapter()
    adapter._resolve_live_adapter = MagicMock(return_value=None)

    app = _create_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post(
            "/matilde/approval",
            json={"channelRef": "telegram:999", "corrToken": "tok-1"},
        )
        assert resp.status == 502
        assert (await resp.json())["success"] is False


@pytest.mark.asyncio
async def test_send_failure_is_502():
    adapter = _make_adapter()
    tg = MagicMock()
    tg.send_matilde_approval = AsyncMock(
        return_value=SendResult(success=False, error="Not connected")
    )
    adapter._resolve_live_adapter = MagicMock(return_value=tg)

    app = _create_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post(
            "/matilde/approval",
            json={"chatId": "1", "corrToken": "tok-1"},
        )
        assert resp.status == 502
        body = await resp.json()
        assert body["success"] is False
        assert body["error"] == "Not connected"


@pytest.mark.asyncio
async def test_idempotency_key_dedups_without_resending():
    """MATILDE-k79: a repeated idempotencyKey returns the cached messageId and
    the adapter is invoked exactly ONCE - no second visible approval prompt."""
    adapter = _make_adapter()
    tg = _mock_telegram_adapter("77")
    adapter._resolve_live_adapter = MagicMock(return_value=tg)

    app = _create_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        first = await cli.post(
            "/matilde/approval",
            json={
                "channelRef": "telegram:1",
                "corrToken": "tok-1",
                "idempotencyKey": "exec-9:approval",
            },
        )
        assert first.status == 200
        assert (await first.json()) == {"success": True, "messageId": "77"}

        second = await cli.post(
            "/matilde/approval",
            json={
                "channelRef": "telegram:1",
                "corrToken": "tok-1",
                "idempotencyKey": "exec-9:approval",
            },
        )
        assert second.status == 200
        assert (await second.json()) == {"success": True, "messageId": "77"}

    # Best-effort dedup: exactly ONE render across both posts.
    tg.send_matilde_approval.assert_awaited_once()


@pytest.mark.asyncio
async def test_auth_required_when_key_set():
    adapter = _make_adapter(api_key="secret-key")
    tg = _mock_telegram_adapter()
    adapter._resolve_live_adapter = MagicMock(return_value=tg)

    app = _create_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        # No bearer -> 401, adapter never touched.
        resp = await cli.post(
            "/matilde/approval",
            json={"chatId": "1", "corrToken": "tok-1"},
        )
        assert resp.status == 401
        tg.send_matilde_approval.assert_not_awaited()

        # Correct bearer -> 200.
        resp = await cli.post(
            "/matilde/approval",
            json={"chatId": "1", "corrToken": "tok-1"},
            headers={"Authorization": "Bearer secret-key"},
        )
        assert resp.status == 200
