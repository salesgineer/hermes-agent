"""Tests for the Matilde file-delivery route (bead MATILDE-0ig).

Covers POST /matilde/document (multipart/form-data) and the TelegramAdapter
send_matilde_document method. Mirrors test_matilde_outbound_routes.py in style:
TestServer/TestClient, adapter mocked via _resolve_live_adapter; adapter-level
tests mock self._bot.
"""

import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import FormData, web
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
    app.router.add_post("/matilde/document", adapter._handle_matilde_document)
    return app


def _mock_tg(message_id="88"):
    tg = MagicMock()
    tg.send_matilde_document = AsyncMock(
        return_value=SendResult(success=True, message_id=message_id)
    )
    return tg


def _form(**fields) -> FormData:
    """Build a multipart body. `file` bytes default to a small PDF stub."""
    form = FormData()
    file_bytes = fields.pop("file", b"%PDF-1.4 stub")
    if file_bytes is not None:
        form.add_field(
            "file",
            file_bytes,
            filename=fields.pop("file_name", "contract.pdf"),
            content_type="application/pdf",
        )
    for k, v in fields.items():
        form.add_field(k, v)
    return form


# ---------------------------------------------------------------------------
# POST /matilde/document
# ---------------------------------------------------------------------------


class TestMatildeDocument:
    @pytest.mark.asyncio
    async def test_valid_multipart_returns_message_id(self):
        adapter = _make_adapter()
        tg = _mock_tg("55")
        adapter._resolve_live_adapter = MagicMock(return_value=tg)

        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/matilde/document",
                data=_form(
                    channelRef="telegram:123",
                    filename="contract-jane.pdf",
                    mimeType="application/pdf",
                    caption="Your contract",
                    idempotencyKey="file:exec-1:abc",
                ),
            )
            assert resp.status == 200
            assert await resp.json() == {"success": True, "messageId": "55"}

        tg.send_matilde_document.assert_awaited_once()
        kwargs = tg.send_matilde_document.await_args.kwargs
        assert kwargs["chat_id"] == "123"
        assert kwargs["filename"] == "contract-jane.pdf"
        assert kwargs["mime_type"] == "application/pdf"
        assert kwargs["caption"] == "Your contract"
        assert kwargs["file"] == b"%PDF-1.4 stub"

    @pytest.mark.asyncio
    async def test_filename_falls_back_to_part_filename(self):
        adapter = _make_adapter()
        tg = _mock_tg()
        adapter._resolve_live_adapter = MagicMock(return_value=tg)
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            # No explicit `filename` field — the file part's filename is used.
            resp = await cli.post(
                "/matilde/document",
                data=_form(channelRef="telegram:1", file_name="from-part.pdf"),
            )
            assert resp.status == 200
        assert tg.send_matilde_document.await_args.kwargs["filename"] == "from-part.pdf"

    @pytest.mark.asyncio
    async def test_missing_file_is_400(self):
        adapter = _make_adapter()
        adapter._resolve_live_adapter = MagicMock(return_value=_mock_tg())
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/matilde/document", data=_form(file=None, channelRef="telegram:1")
            )
            assert resp.status == 400

    @pytest.mark.asyncio
    async def test_missing_channel_is_400(self):
        adapter = _make_adapter()
        adapter._resolve_live_adapter = MagicMock(return_value=_mock_tg())
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post("/matilde/document", data=_form(filename="x.pdf"))
            assert resp.status == 400

    @pytest.mark.asyncio
    async def test_no_live_adapter_is_502(self):
        adapter = _make_adapter()
        adapter._resolve_live_adapter = MagicMock(return_value=None)
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/matilde/document", data=_form(channelRef="telegram:1")
            )
            assert resp.status == 502

    @pytest.mark.asyncio
    async def test_send_failure_is_502(self):
        adapter = _make_adapter()
        tg = MagicMock()
        tg.send_matilde_document = AsyncMock(
            return_value=SendResult(success=False, error="too big")
        )
        adapter._resolve_live_adapter = MagicMock(return_value=tg)
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/matilde/document", data=_form(channelRef="telegram:1")
            )
            assert resp.status == 502
            assert (await resp.json())["error"] == "too big"

    @pytest.mark.asyncio
    async def test_idempotency_key_dedups_without_resending(self):
        adapter = _make_adapter()
        tg = _mock_tg("77")
        adapter._resolve_live_adapter = MagicMock(return_value=tg)
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            first = await cli.post(
                "/matilde/document",
                data=_form(channelRef="telegram:1", idempotencyKey="dup-key"),
            )
            assert first.status == 200
            second = await cli.post(
                "/matilde/document",
                data=_form(channelRef="telegram:1", idempotencyKey="dup-key"),
            )
            assert second.status == 200
            assert await second.json() == {"success": True, "messageId": "77"}

        # Best-effort dedup: the adapter was invoked exactly ONCE across both posts.
        tg.send_matilde_document.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_auth_required_when_key_set(self):
        adapter = _make_adapter(api_key="sk")
        tg = _mock_tg()
        adapter._resolve_live_adapter = MagicMock(return_value=tg)
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/matilde/document", data=_form(channelRef="telegram:1")
            )
            assert resp.status == 401
            tg.send_matilde_document.assert_not_awaited()

            resp = await cli.post(
                "/matilde/document",
                data=_form(channelRef="telegram:1"),
                headers={"Authorization": "Bearer sk"},
            )
            assert resp.status == 200


# ---------------------------------------------------------------------------
# Adapter-level tests (mirror test_matilde_outbound_routes.py)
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
    adapter._metadata_thread_id = MagicMock(return_value=None)
    adapter._reply_to_message_id_for_send = MagicMock(return_value=None)
    adapter._thread_kwargs_for_send = MagicMock(return_value={})
    return adapter


class TestSendMatildeDocument:
    @pytest.mark.asyncio
    async def test_streams_bytes_to_send_document(self):
        adapter = _make_tg_adapter()
        mock_msg = MagicMock()
        mock_msg.message_id = 91
        adapter._bot.send_document = AsyncMock(return_value=mock_msg)

        result = await adapter.send_matilde_document(
            chat_id="123",
            file=b"PDFBYTES",
            filename="c.pdf",
            caption="cap",
            mime_type="application/pdf",
        )
        assert result.success is True
        assert result.message_id == "91"
        kwargs = adapter._bot.send_document.call_args[1]
        assert kwargs["chat_id"] == 123
        assert kwargs["filename"] == "c.pdf"
        assert kwargs["caption"] == "cap"
        # No temp file: an in-memory stream carrying the exact bytes is passed.
        stream = kwargs["document"]
        assert stream.read() == b"PDFBYTES"

    @pytest.mark.asyncio
    async def test_not_connected_returns_failure(self):
        adapter = _make_tg_adapter()
        adapter._bot = None
        result = await adapter.send_matilde_document(
            chat_id="1", file=b"x", filename="x.pdf"
        )
        assert result.success is False

    @pytest.mark.asyncio
    async def test_send_error_returns_failure(self):
        adapter = _make_tg_adapter()
        adapter._bot.send_document = AsyncMock(side_effect=RuntimeError("upload cap"))
        result = await adapter.send_matilde_document(
            chat_id="1", file=b"x", filename="x.pdf"
        )
        assert result.success is False
        assert "upload cap" in result.error
