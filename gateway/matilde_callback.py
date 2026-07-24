"""Bounded delivery policy for Matilde approval callbacks.

The Telegram adapter supplies the live callback identity and UI operations. This
module owns the request serialization, typed core-result policy, and the single
lease-aware retry so that those rules can be tested without Telegram objects or
real time passing.
"""

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Mapping, Optional


logger = logging.getLogger(__name__)

RETRY_DELAY_SECONDS = 31.0
MAX_SENDER_REF = "9223372036854775807"
RESOLVING_OUTCOMES = frozenset({"signalled", "already_resolved"})
HANDLED_OUTCOMES = frozenset(
    {
        "signalled",
        "already_resolved",
        "wrong_sender",
        "wrong_channel",
        "stale_round",
        "expired",
    }
)

ClientFactory = Callable[..., Any]
RetryScheduler = Callable[[float, Callable[[], Awaitable[None]]], Any]
EventEmitter = Callable[[str, Mapping[str, Any]], None]
RetryResolutionHandler = Callable[[str], Awaitable[None]]


@dataclass(frozen=True)
class CallbackSubmissionResult:
    """The immediate outcome of attempting one Matilde callback delivery."""

    outcome: Optional[str] = None
    retry_scheduled: bool = False
    invalid_sender: bool = False

    @property
    def should_clear_keyboard(self) -> bool:
        return self.outcome in RESOLVING_OUTCOMES


def _canonical_sender_ref(sender_id: Any) -> Optional[str]:
    """Return a positive canonical signed-int64 Telegram sender identifier."""
    if isinstance(sender_id, bool):
        return None
    if isinstance(sender_id, int):
        if 0 < sender_id <= int(MAX_SENDER_REF):
            return str(sender_id)
        return None
    if not isinstance(sender_id, str):
        return None
    if (
        not sender_id.isascii()
        or not sender_id.isdecimal()
        or sender_id[0] not in "123456789"
        or len(sender_id) > len(MAX_SENDER_REF)
        or (
            len(sender_id) == len(MAX_SENDER_REF)
            and sender_id > MAX_SENDER_REF
        )
    ):
        return None
    return sender_id


def has_authenticated_sender(sender_id: Any) -> bool:
    """Whether a Telegram callback exposes one valid live user identifier."""
    return _canonical_sender_ref(sender_id) is not None


def _serialize_body(
    *,
    corr_token: str,
    decision: str,
    chat_id: Any,
    message_id: Any,
    callback_id: Any,
    sender_ref: str,
) -> bytes:
    """Build the sole deterministic body used by the initial POST and retry."""
    payload = {
        "corrToken": corr_token,
        "decision": decision,
        "channelRef": f"telegram:{chat_id}",
        "messageId": message_id,
        "callbackId": callback_id,
        "senderRef": sender_ref,
    }
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def _default_client_factory(*, timeout: float) -> Any:
    import httpx

    return httpx.AsyncClient(timeout=timeout)


def _default_schedule_retry(
    delay_seconds: float, retry: Callable[[], Awaitable[None]]
) -> asyncio.Task:
    async def _delayed_retry() -> None:
        await asyncio.sleep(delay_seconds)
        await retry()

    return asyncio.create_task(_delayed_retry())


def _default_emit_event(name: str, fields: Mapping[str, Any]) -> None:
    """Log only static retry metadata; callback content and auth stay private."""
    logger.info(name, extra={"event": name, **fields})


def _handled_outcome(response: Any) -> Optional[str]:
    """Return a recognized typed handled outcome, otherwise keep the retry path."""
    status_code = getattr(response, "status_code", None)
    if not isinstance(status_code, int) or not 200 <= status_code < 300:
        return None
    try:
        body = response.json()
    except Exception:
        return None
    if not isinstance(body, dict) or body.get("ok") is not True:
        return None
    outcome = body.get("outcome")
    if outcome not in HANDLED_OUTCOMES:
        return None
    return outcome


async def _post_once(
    *,
    callback_url: str,
    headers: Mapping[str, str],
    body: bytes,
    client_factory: ClientFactory,
) -> Optional[str]:
    """Perform one POST without exposing transport or response details in logs."""
    try:
        async with client_factory(timeout=10.0) as client:
            response = await client.post(callback_url, content=body, headers=headers)
    except Exception:
        return None
    return _handled_outcome(response)


async def submit_matilde_callback(
    *,
    callback_url: str,
    callback_token: Optional[str],
    corr_token: str,
    decision: str,
    chat_id: Any,
    message_id: Any,
    callback_id: Any,
    sender_id: Any,
    client_factory: Optional[ClientFactory] = None,
    schedule_retry: Optional[RetryScheduler] = None,
    emit_event: Optional[EventEmitter] = None,
    on_retry_resolved: Optional[RetryResolutionHandler] = None,
) -> CallbackSubmissionResult:
    """Submit a callback once and schedule at most one exact-body retry.

    Only typed handled core results can settle the UI. All unknown, transport,
    malformed, non-2xx, and internal responses leave the keyboard visible and
    get one retry after the core's 30-second claim lease plus one second.
    """
    sender_ref = _canonical_sender_ref(sender_id)
    if sender_ref is None:
        return CallbackSubmissionResult(invalid_sender=True)

    client_factory = client_factory or _default_client_factory
    schedule_retry = schedule_retry or _default_schedule_retry
    emit_event = emit_event or _default_emit_event

    headers = {"Content-Type": "application/json"}
    if callback_token:
        headers["Authorization"] = f"Bearer {callback_token}"
    body = _serialize_body(
        corr_token=corr_token,
        decision=decision,
        chat_id=chat_id,
        message_id=message_id,
        callback_id=callback_id,
        sender_ref=sender_ref,
    )

    outcome = await _post_once(
        callback_url=callback_url,
        headers=headers,
        body=body,
        client_factory=client_factory,
    )
    if outcome in HANDLED_OUTCOMES:
        return CallbackSubmissionResult(outcome=outcome)

    async def _retry_once() -> None:
        retry_outcome = await _post_once(
            callback_url=callback_url,
            headers=headers,
            body=body,
            client_factory=client_factory,
        )
        if retry_outcome in RESOLVING_OUTCOMES:
            emit_event("callback.retry_succeeded", {"attempt": 2})
            if on_retry_resolved is not None:
                try:
                    await on_retry_resolved(retry_outcome)
                except Exception:
                    pass
            return
        emit_event("callback.retry_exhausted", {"attempt": 2})

    emit_event(
        "callback.retry_scheduled",
        {"attempt": 2, "delay_seconds": RETRY_DELAY_SECONDS},
    )
    schedule_retry(RETRY_DELAY_SECONDS, _retry_once)
    return CallbackSubmissionResult(retry_scheduled=True)
