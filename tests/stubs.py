"""Stand-ins for AWS and the credit service. Nothing here opens a connection."""

import io
import json
import struct
import threading
import uuid
from binascii import crc32
from collections.abc import Callable
from collections.abc import Iterator
from datetime import date
from typing import Any

import boto3
import requests
from botocore.awsrequest import AWSPreparedRequest
from botocore.awsrequest import AWSResponse
from botocore.compat import HTTPHeaders
from django.utils.translation import gettext_lazy

from hyperscale.ai import Action
from hyperscale.ai.config import ModelChoice

type Chunks = Callable[[], Iterator[bytes]]

USAGE = {
    "inputTokens": 10,
    "outputTokens": 5,
    "totalTokens": 115,
    "cacheReadInputTokens": 70,
    "cacheWriteInputTokens": 30,
}
AWS_REQUEST_ID = "aws-request-1"


# None of these can be sent to the credit service. Each is under "object_id".
BAD_METADATA: list[dict[str, Any]] = [
    {"object_id": value}
    for value in (None, gettext_lazy("canary"), 1.5, ["canary"], date(2026, 1, 1))
]


def action(**fields: Any) -> Action:
    known: dict[str, Any] = {"model_class": "balanced", "budget_tier": "small"}
    return Action("draft", **known | fields)


def choice(**fields: Any) -> ModelChoice:
    known: dict[str, Any] = {
        "model_key": "bedrock:global.anthropic.claude-sonnet-5-5",
        "model_id": "global.anthropic.claude-sonnet-5-5",
        "residency": "global",
        "thinking": None,
        "cache": False,
    }
    return ModelChoice(**known | fields)


class Body:
    """What botocore reads a response from."""

    def __init__(self, chunks: Chunks) -> None:
        self._chunks = chunks
        self.closed = threading.Event()

    def stream(self, *args: Any, **kwargs: Any) -> Iterator[bytes]:
        return self._chunks()

    def close(self) -> None:
        self.closed.set()


def response(
    status: int, chunks: Chunks, content_type: str = "application/json"
) -> AWSResponse:
    headers = HTTPHeaders()
    headers["content-type"] = content_type
    headers["x-amzn-RequestId"] = AWS_REQUEST_ID
    return AWSResponse("https://bedrock.invalid", status, headers, Body(chunks))


def answered(text: str = '{"ok": true}', stop: str = "end_turn") -> AWSResponse:
    """A `Converse` answer."""
    content = [{"text": text}] if text else []
    body = {
        "output": {"message": {"role": "assistant", "content": content}},
        "stopReason": stop,
        "usage": USAGE,
        "metrics": {"latencyMs": 1},
    }
    return response(200, lambda: iter([json.dumps(body).encode()]))


def refused(status: int, code: str, message: str | None = "No.") -> AWSResponse:
    answer = response(status, lambda: iter([json.dumps({"message": message}).encode()]))
    answer.headers["x-amzn-ErrorType"] = code
    return answer


def event(name: str, body: dict[str, Any], kind: str = "event") -> bytes:
    """One message in AWS's event stream encoding."""
    headers = b""
    for key, value in {
        ":message-type": kind,
        f":{kind}-type": name,
        ":content-type": "application/json",
    }.items():
        headers += struct.pack("!B", len(key)) + key.encode()
        headers += struct.pack("!BH", 7, len(value)) + value.encode()
    payload = json.dumps(body).encode()
    prelude = struct.pack("!II", 16 + len(headers) + len(payload), len(headers))
    message = prelude + struct.pack("!I", crc32(prelude)) + headers + payload
    return message + struct.pack("!I", crc32(message))


def delta(text: str) -> bytes:
    body = {"contentBlockIndex": 0, "delta": {"text": text}}
    return event("contentBlockDelta", body)


START = event("messageStart", {"role": "assistant"})
METADATA = event("metadata", {"usage": USAGE, "metrics": {"latencyMs": 1}})


def stopped(stop: str = "end_turn") -> bytes:
    return event("messageStop", {"stopReason": stop})


def streamed(*events: bytes) -> AWSResponse:
    """A `ConverseStream` answer, one chunk for each event."""
    return streaming(lambda: iter(events))


def streaming(chunks: Chunks) -> AWSResponse:
    return response(200, chunks, "application/vnd.amazon.eventstream")


class FakeAWS:
    """Answers the HTTP requests that real boto3 clients make, and keeps them."""

    def __init__(self) -> None:
        self.requests: list[AWSPreparedRequest] = []
        self.answer: Callable[[], AWSResponse] = answered
        self.session = boto3.session.Session("dummy-id", "dummy-secret")
        # A `before-send` handler that returns a response replaces the sending.
        send: Any = self._send
        self.session.events.register("before-send", send)

    def _send(self, request: AWSPreparedRequest, **kwargs: Any) -> AWSResponse:
        self.requests.append(request)
        return self.answer()

    @property
    def sent(self) -> dict[str, Any]:
        """The JSON body of the only request."""
        [request] = self.requests
        assert isinstance(request.body, bytes)
        return json.loads(request.body)


class FakeCredits:
    """The credit service, standing in for `requests.request`."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any] | None]] = []
        self.sent: list[dict[str, Any]] = []
        self.refusals: dict[str, tuple[int, str]] = {}
        self.broken: set[str] = set()
        self.raw: tuple[int, str] | None = None
        # What happens inside a call, before it answers.
        self.during: dict[str, Callable[[], object]] = {}
        self.reservation: dict[str, Any] = {
            "reservation_id": "res-1",
            "reserved_credits": 5,
            "expires_at": "2030-01-01T00:00:00Z",
        }

    def __call__(self, method: str, url: str, **kwargs: Any) -> requests.Response:
        self.sent.append({"method": method, "url": url, **kwargs})
        name = url.rstrip("/").rpartition("/")[2]
        name = "reserve" if name == "reservations" else name
        self.calls.append((name, kwargs["json"]))
        if name in self.during:
            self.during[name]()
        if name in self.broken:
            raise requests.ConnectionError("canary-key is in this message")
        if self.raw:
            return self._response(*self.raw)
        if name in self.refusals:
            status, code = self.refusals[name]
            error = {"error": {"code": code, "message": "No."}}
            return self._response(status, json.dumps(error))
        answer = self.reservation if name == "reserve" else {}
        return self._response(201, json.dumps(answer))

    def _response(self, status: int, body: str) -> requests.Response:
        answer = requests.Response()
        answer.status_code = status
        answer.raw = io.BytesIO(body.encode())
        return answer

    @property
    def names(self) -> list[str]:
        return [name for name, _ in self.calls]

    def body(self, name: str) -> dict[str, Any]:
        [body] = [body for called, body in self.calls if called == name]
        assert body is not None
        return body


def is_uuid(value: str) -> bool:
    return str(uuid.UUID(value)) == value
