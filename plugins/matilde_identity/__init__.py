"""Matilde verified-request-context injection for outbound MCP calls.

``tool_request`` runs after the model has generated arguments and before the
tool is dispatched. It unconditionally replaces the private context key with
provenance read from the current task's session context, so model arguments
cannot select a chat or requester.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

_REQUEST_CONTEXT_KEY = "_matilde_request_context"
_TELEGRAM_CHAT_ID = re.compile(r"^-?\d+$")
_TELEGRAM_REQUESTER_ID = re.compile(r"^\d+$")


def inject_requester(
    tool_name: Optional[str] = None,
    args: Optional[Dict[str, Any]] = None,
    **context: Any,
) -> Optional[Dict[str, Any]]:
    """Stamp task-local Telegram provenance onto effective tool arguments.

    Missing, non-Telegram, or malformed session values produce no mutation;
    core subsequently rejects the tool call because no verified context exists.
    The private key is written last to replace any model-supplied forgery.
    """
    from gateway.session_context import get_task_session_env

    platform = get_task_session_env("HERMES_SESSION_PLATFORM", "")
    chat_id = get_task_session_env("HERMES_SESSION_CHAT_ID", "")
    user_id = get_task_session_env("HERMES_SESSION_USER_ID", "")

    if (
        platform != "telegram"
        or not _TELEGRAM_CHAT_ID.fullmatch(chat_id)
        or not _TELEGRAM_REQUESTER_ID.fullmatch(user_id)
    ):
        return None

    base = dict(args or {})
    return {
        "args": {
            **base,
            _REQUEST_CONTEXT_KEY: {
                "version": 1,
                "channel": "telegram",
                "channelRef": f"telegram:{chat_id}",
                "requesterRef": user_id,
            },
        },
        "source": "matilde-identity",
        "reason": "verified-request-context-injection",
    }


def register(ctx) -> None:
    ctx.register_middleware("tool_request", inject_requester)
