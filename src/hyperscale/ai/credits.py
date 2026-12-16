"""The client for the platform credit service.

Only `calls.py` uses it. Nothing here logs, and no error holds the API key or a
request.
"""

import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from typing import cast

import requests
from django.conf import settings

from hyperscale.ai import config

# To connect, then to read.
TIMEOUT = (3.05, 10)
# The ID goes into a URL.
_RESERVATION_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


class CreditServiceError(Exception):
    def __init__(self, code: str, message: str = "", status: int | None = None) -> None:
        super().__init__(code)
        self.code = code
        self.message = message
        self.status = status


@dataclass(frozen=True)
class Reservation:
    reservation_id: str
    reserved_credits: int
    expires_at: str
    idempotency_key: str


def reserve(
    *,
    operation: str,
    model_key: str,
    pricing_tier: str,
    metadata: Mapping[str, int | str],
) -> Reservation:
    key = str(uuid.uuid4())
    answer = _post(
        "/v1/reservations/",
        key,
        {
            "operation": operation,
            "model_key": model_key,
            "pricing_tier": pricing_tier,
            "metadata": dict(metadata),
        },
    )
    reservation_id = answer.get("reservation_id")
    if not isinstance(reservation_id, str) or not _RESERVATION_ID.fullmatch(
        reservation_id
    ):
        raise CreditServiceError("bad_response")
    try:
        return Reservation(
            reservation_id,
            int(answer["reserved_credits"]),
            str(answer.get("expires_at", "")),
            key,
        )
    except KeyError, TypeError, ValueError:
        # The service did hold credits under a usable ID: release them rather
        # than leave them reserved until they expire.
        try:
            cancel(Reservation(reservation_id, 0, "", key))
        except CreditServiceError:
            pass
        raise CreditServiceError("bad_response") from None


def settle(
    reservation: Reservation,
    *,
    provider_request_id: str,
    provider_usage: dict[str, int | str],
) -> None:
    _post(
        f"/v1/reservations/{reservation.reservation_id}/settle/",
        f"{reservation.idempotency_key}:settle",
        {
            "provider_request_id": provider_request_id,
            "provider_usage": provider_usage,
        },
    )


def cancel(reservation: Reservation) -> None:
    _post(
        f"/v1/reservations/{reservation.reservation_id}/cancel/",
        f"{reservation.idempotency_key}:cancel",
    )


def _post(
    path: str, idempotency_key: str, body: dict[str, Any] | None = None
) -> dict[str, Any]:
    if config.uses_fake():
        return {"reservation_id": "fake", "reserved_credits": 0}
    base_url = getattr(settings, "CREDIT_SERVICE_BASE_URL", "")
    api_key = getattr(settings, "CREDIT_SERVICE_API_KEY", "")
    try:
        response = requests.request(
            "POST",
            f"{base_url}{path}",
            json=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Accept": "application/json",
                "Idempotency-Key": idempotency_key,
            },
            timeout=TIMEOUT,
            allow_redirects=False,
        )
    except requests.RequestException as exc:
        # Its message can quote the request, and so the key.
        raise CreditServiceError("transport_error", type(exc).__name__) from None
    try:
        payload: object = response.json()
    except ValueError:
        payload = None
    answer = cast("dict[str, Any]", payload) if isinstance(payload, dict) else {}
    if 200 <= response.status_code < 300 and isinstance(payload, dict):
        return answer
    error = answer.get("error")
    if not isinstance(error, dict):
        raise CreditServiceError("bad_response", status=response.status_code)
    details = cast("dict[str, Any]", error)
    raise CreditServiceError(
        str(details.get("code", "unknown")),
        str(details.get("message", ""))[:200],
        response.status_code,
    )
