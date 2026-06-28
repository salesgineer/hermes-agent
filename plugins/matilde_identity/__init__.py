"""Matilde identity-injection middleware.

Stamps a *verified* requester id onto every outbound MCP tool call so the
identity carried into a tool can never be forged by the LLM.

Why a ``tool_request`` middleware (not a ``pre_tool_call`` hook)?
    Observer hooks (``pre_tool_call``) can only observe or block — they cannot
    mutate the tool args. ``tool_request`` middleware runs server-side *after*
    the LLM emits the tool call (model_tools.py / agent/tool_executor.py) and
    *before* dispatch, and it may rewrite the effective args. Because it runs
    last and overwrites the key unconditionally, any LLM-supplied
    ``_matilde_requester_ref`` is discarded — the server always wins.

The verified user id comes from the gateway's per-task session context
(``HERMES_SESSION_USER_ID``), set by the identity/auth chain when a message is
authenticated. When there is no session user (CLI, cron, unauthenticated
paths) the middleware is a no-op and injects nothing.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

_REQUESTER_KEY = "_matilde_requester_ref"


def inject_requester(
    tool_name: Optional[str] = None,
    args: Optional[Dict[str, Any]] = None,
    **context: Any,
) -> Optional[Dict[str, Any]]:
    """tool_request middleware: stamp the verified requester onto tool args.

    Returns a middleware mutation dict ``{"args", "source", "reason"}`` when a
    verified session user is present, else ``None`` (contributing no change).
    The injected key is appended last, so it overwrites any value the LLM tried
    to supply for :data:`_REQUESTER_KEY`.
    """
    from gateway.session_context import get_session_env

    user_id = get_session_env("HERMES_SESSION_USER_ID", "")
    if not user_id:
        return None

    base = dict(args or {})
    return {
        "args": {**base, _REQUESTER_KEY: user_id},
        "source": "matilde-identity",
        "reason": "verified-user-injection",
    }


def register(ctx) -> None:
    ctx.register_middleware("tool_request", inject_requester)
