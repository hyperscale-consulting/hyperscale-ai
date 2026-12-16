import asyncio
import base64
import copy
import json
import logging
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler
from http.server import HTTPServer
from typing import Any
from urllib.parse import unquote

import pytest
from botocore.awsrequest import AWSResponse
from botocore.exceptions import EndpointConnectionError
from botocore.exceptions import NoCredentialsError
from botocore.exceptions import ReadTimeoutError
from opentelemetry.trace import NoOpTracer
from opentelemetry.trace import NoOpTracerProvider
from opentelemetry.trace import Span
from opentelemetry.trace import Tracer
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.models.instrumented import InstrumentationSettings
from urllib3.exceptions import ProtocolError

from hyperscale.ai import bedrock
from hyperscale.ai import CachePoint
from hyperscale.ai import Document
from hyperscale.ai import Image
from hyperscale.ai.bedrock import NoAnswer
from hyperscale.ai.bedrock import Reply
from hyperscale.ai.bedrock import Request
from hyperscale.ai.bedrock import Usage
from tests.stubs import answered
from tests.stubs import AWS_REQUEST_ID
from tests.stubs import choice
from tests.stubs import delta
from tests.stubs import event
from tests.stubs import FakeAWS
from tests.stubs import METADATA
from tests.stubs import refused
from tests.stubs import START
from tests.stubs import stopped
from tests.stubs import streamed
from tests.stubs import streaming

SCHEMA = {
    "type": "object",
    "properties": {"ok": {"type": "boolean"}},
    "required": ["ok"],
    "additionalProperties": False,
}
both_ways = pytest.mark.parametrize("stream", [False, True])


def request(*parts: Any, **fields: Any) -> Request:
    known: dict[str, Any] = {
        "instructions": "Be brief.",
        "parts": parts or ("hello",),
        "schema": SCHEMA,
        "max_tokens": 4000,
        "timeout": 30,
    }
    return Request(**known | fields)


def send(request: Request, *, stream: bool = False, **fields: Any) -> Reply:
    return asyncio.run(bedrock.send(choice(**fields), request, stream=stream))


def no_answer(request: Request, *, stream: bool = False) -> NoAnswer:
    with pytest.raises(NoAnswer) as caught:
        send(request, stream=stream)
    return caught.value


@both_ways
def test_request_shape(aws: FakeAWS, stream: bool) -> None:
    aws.answer = whole_stream if stream else answered

    send(request(), stream=stream)

    [sent] = aws.requests
    operation = "converse-stream" if stream else "converse"
    assert unquote(sent.url) == (
        "https://bedrock-runtime.eu-west-2.amazonaws.com"
        f"/model/global.anthropic.claude-sonnet-5-5/{operation}"
    )
    body = aws.sent
    schema = body["outputConfig"]["textFormat"]["structure"]["jsonSchema"]
    assert json.loads(schema.pop("schema")) == SCHEMA
    assert schema == {"name": "final_result"}
    # The whole body, so nothing else is sent: no tools, thinking or temperature.
    assert body == {
        "system": [{"text": "Be brief."}],
        "messages": [{"role": "user", "content": [{"text": "hello"}]}],
        "inferenceConfig": {"maxTokens": 4000},
        "outputConfig": {
            "textFormat": {"type": "json_schema", "structure": {"jsonSchema": schema}}
        },
    }


def test_the_region_is_pinned(aws: FakeAWS, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")

    send(request(), model_id="anthropic.claude-sonnet-5-5", residency="uk")

    [sent] = aws.requests
    assert sent.url.startswith("https://bedrock-runtime.eu-west-2.amazonaws.com/")
    assert "/model/anthropic.claude-sonnet-5-5/" in unquote(sent.url)


def test_files_are_sent_whole_under_neutral_names(aws: FakeAWS) -> None:
    scan = Document(b"scan", "application/pdf")

    send(request(Image(b"photo", "image/jpeg"), "read these", scan, scan))

    photo_data = base64.b64encode(b"photo").decode()
    scan_data = base64.b64encode(b"scan").decode()
    [message] = aws.sent["messages"]
    assert message["content"] == [
        {"image": {"format": "jpeg", "source": {"bytes": photo_data}}},
        {"text": "read these"},
        *(
            {"document": {"name": n, "format": "pdf", "source": {"bytes": scan_data}}}
            for n in ("Document 1", "Document 2")
        ),
    ]


def test_blank_instructions_are_left_out(aws: FakeAWS) -> None:
    send(request(instructions=" \n"))

    assert aws.sent["system"] == []


def test_the_callers_schema_is_not_changed(aws: FakeAWS) -> None:
    schema = {"type": "object", "properties": {"n": {"type": "integer", "minimum": 1}}}
    before = copy.deepcopy(schema)

    send(request(schema=schema))

    assert schema == before


class Line(BaseModel):
    amount: int


class Invoice(BaseModel):
    lines: list[Line]
    largest: Line | None


NESTED: dict[str, Any] = {
    "type": "object",
    "properties": {
        "a": {"type": "object", "properties": {"b": {"type": "string"}}},
        "c": {"type": "array", "items": {"type": "object", "properties": {}}},
    },
}


@pytest.mark.parametrize("schema", [NESTED, Invoice.model_json_schema()])
def test_every_object_is_closed_as_bedrock_insists(
    aws: FakeAWS, schema: dict[str, Any]
) -> None:
    """pydantic-ai adds `additionalProperties` where `type` is exactly "object".

    Where it doesn't, the fakes refuse the schema: see test_schemas.py.
    """
    assert "additionalProperties" not in json.dumps(schema)

    send(request(schema=schema))

    output = aws.sent["outputConfig"]["textFormat"]["structure"]["jsonSchema"]
    found: list[Any] = []

    def note_objects(value: dict[str, Any]) -> dict[str, Any]:
        if value.get("type") == "object":
            found.append(value.get("additionalProperties"))
        return value

    json.loads(output["schema"], object_hook=note_objects)
    assert found == [False] * json.dumps(schema).count('"object"')
    assert len(found) > 1


@pytest.mark.parametrize(
    "setting,own,sent",
    [
        (None, None, None),
        ("low", None, "low"),
        ("low", "high", "high"),
        (None, "medium", "medium"),
    ],
)
def test_effort_on_the_action_beats_the_setting(
    aws: FakeAWS, setting: str | None, own: str | None, sent: str | None
) -> None:
    send(request(effort=own), thinking=setting)

    extra = aws.sent.get("additionalModelRequestFields", {})
    assert extra.get("output_config") == (sent and {"effort": sent})
    assert ("thinking" in extra) is (sent is not None)


def test_cache_points_only_where_marked_and_only_when_on(aws: FakeAWS) -> None:
    def cached(*parts: Any, cache: bool) -> tuple[list[Any], list[Any]]:
        aws.requests.clear()
        send(request(*parts), cache=cache)
        return aws.sent["system"], aws.sent["messages"][0]["content"]

    system, a, b = {"text": "Be brief."}, {"text": "a"}, {"text": "b"}
    point = {"cachePoint": {"type": "default", "ttl": "5m"}}
    assert cached("a", CachePoint(), "b", cache=True) == ([system], [a, point, b])
    assert cached("a", "b", cache=True) == ([system], [a, b])
    assert cached("a", CachePoint(), "b", cache=False) == ([system], [a, b])
    # First in the prompt, it covers what comes before: the instructions.
    point = {"cachePoint": {"type": "default"}}
    assert cached(CachePoint(), "b", cache=True) == ([system, point], [b])
    assert cached(CachePoint(), "b", cache=False) == ([system], [b])


def test_a_cache_point_with_nothing_before_it(aws: FakeAWS) -> None:
    send(request(CachePoint(), "a", instructions=""), cache=True)

    assert aws.sent["system"] == []
    assert aws.sent["messages"][0]["content"] == [{"text": "a"}]


def test_a_cache_point_after_a_pdf(aws: FakeAWS) -> None:
    scan = Document(b"scan", "application/pdf")

    send(request(scan, CachePoint(), "read it"), cache=True)

    [message] = aws.sent["messages"]
    assert [next(iter(part)) for part in message["content"]] == [
        "document",
        "cachePoint",
        "text",
    ]


def whole_stream() -> AWSResponse:
    return streamed(START, delta('{"ok": '), delta("true}"), stopped(), METADATA)


@both_ways
def test_reply(aws: FakeAWS, stream: bool) -> None:
    aws.answer = whole_stream if stream else answered

    assert send(request(), stream=stream) == Reply(
        text='{"ok": true}',
        stop="end_turn",
        # AWS reports cached tokens beside `inputTokens`. Ours are the total.
        usage=Usage(
            input_tokens=110,
            output_tokens=5,
            cache_read_tokens=70,
            cache_write_tokens=30,
        ),
        request_id=AWS_REQUEST_ID,
    )


@both_ways
@pytest.mark.parametrize("stop", ["max_tokens", "refusal", "content_filtered", "new"])
def test_the_stop_reason_is_bedrocks_own(aws: FakeAWS, stop: str, stream: bool) -> None:
    aws.answer = lambda: (
        streamed(START, stopped(stop), METADATA) if stream else answered("", stop)
    )

    reply = send(request(), stream=stream)

    assert (reply.stop, reply.text) == (stop, "")


def test_content_is_not_in_a_repr() -> None:
    canaries = request("canary", instructions="canary", schema={"title": "canary"})

    assert "canary" not in repr(canaries)
    assert "canary" not in repr(Reply("canary", "end_turn", Usage(1, 1, 0, 0), "id"))


def slow_read() -> AWSResponse:
    raise ReadTimeoutError(endpoint_url="https://bedrock.invalid")


@both_ways
@pytest.mark.parametrize("configured", ["1", "5"])
@pytest.mark.parametrize("mode", ["legacy", "standard", "adaptive"])
@pytest.mark.parametrize(
    "answer,reason",
    [
        (lambda: refused(429, "ThrottlingException"), "model_error"),
        (lambda: refused(500, "InternalServerException"), "model_error"),
        (slow_read, "timeout"),
    ],
    ids=["429", "500", "read timeout"],
)
def test_one_attempt_only(
    aws: FakeAWS,
    monkeypatch: pytest.MonkeyPatch,
    answer: Callable[[], AWSResponse],
    reason: str,
    mode: str,
    configured: str,
    stream: bool,
) -> None:
    # An app's own environment can't bring retries back.
    monkeypatch.setenv("AWS_MAX_ATTEMPTS", configured)
    monkeypatch.setenv("AWS_RETRY_MODE", mode)
    aws.answer = answer

    assert no_answer(request(), stream=stream).reason == reason
    assert len(aws.requests) == 1


@both_ways
def test_a_refused_call_says_what_aws_said(aws: FakeAWS, stream: bool) -> None:
    aws.answer = lambda: refused(403, "AccessDeniedException", "Not authorised.")

    failure = no_answer(request(), stream=stream)

    assert vars(failure) == {
        "reason": "model_error",
        "status": 403,
        "request_id": AWS_REQUEST_ID,
        "error_code": "AccessDeniedException",
        "aws_message": "Not authorised.",
    }


def test_aws_may_say_nothing(aws: FakeAWS) -> None:
    aws.answer = lambda: refused(403, "AccessDeniedException", None)

    assert no_answer(request()).aws_message == ""


def test_a_failed_connection(aws: FakeAWS) -> None:
    def fail() -> AWSResponse:
        raise EndpointConnectionError(endpoint_url="https://bedrock.invalid")

    aws.answer = fail

    failure = no_answer(request())

    assert (failure.reason, failure.status) == ("model_error", None)
    assert failure.error_code == "EndpointConnectionError"


def broken_connection() -> AWSResponse:
    def chunks() -> Iterator[bytes]:
        yield START + delta("half an ans")
        raise ProtocolError("Connection broken")

    return streaming(chunks)


def error_event() -> AWSResponse:
    problem = event("throttlingException", {"message": "Slow down."}, "exception")
    return streamed(START, delta("half"), problem)


@pytest.mark.parametrize(
    "answer,code",
    [
        (broken_connection, "ProtocolError"),
        (error_event, "throttlingException"),
        (lambda: streamed(START, delta("half")), "incomplete"),
        (lambda: streamed(START, delta("half"), stopped()), "incomplete"),
        (lambda: streamed(), "incomplete"),
    ],
    ids=["broken", "error event", "no stop", "no usage", "nothing"],
)
def test_a_stream_that_breaks_is_no_answer(
    aws: FakeAWS, answer: Callable[[], AWSResponse], code: str
) -> None:
    aws.answer = answer

    failure = no_answer(request(), stream=True)

    assert (failure.reason, failure.error_code) == ("model_error", code)
    assert failure.request_id == AWS_REQUEST_ID


def test_a_stream_that_breaks_after_the_whole_answer_is_an_answer(
    aws: FakeAWS,
) -> None:
    def chunks() -> Iterator[bytes]:
        yield START + delta("{}") + stopped() + METADATA
        raise ProtocolError("Connection broken")

    aws.answer = lambda: streaming(chunks)

    assert send(request(), stream=True).text == "{}"


def test_cancelled_after_the_whole_answer_is_an_answer(aws: FakeAWS) -> None:
    """It was paid for, so the caller needs its usage in order to settle."""
    whole, finish = threading.Event(), threading.Event()

    def chunks() -> Iterator[bytes]:
        yield START + delta("{}") + stopped() + METADATA
        whole.set()
        finish.wait(5)

    async def cancel_late() -> Reply:
        sending = asyncio.create_task(bedrock.send(choice(), request(), stream=True))
        await asyncio.to_thread(whole.wait, 5)
        sending.cancel()
        try:
            return await sending
        finally:
            finish.set()

    aws.answer = lambda: streaming(chunks)

    assert asyncio.run(cancel_late()).text == "{}"


def test_cancelled_before_the_whole_answer(aws: FakeAWS) -> None:
    half, finish = threading.Event(), threading.Event()

    def chunks() -> Iterator[bytes]:
        yield START + delta("{}") + stopped()
        half.set()
        finish.wait(5)

    async def cancel_early() -> None:
        sending = asyncio.create_task(bedrock.send(choice(), request(), stream=True))
        await asyncio.to_thread(half.wait, 5)
        sending.cancel()
        try:
            await sending
        finally:
            finish.set()

    aws.answer = lambda: streaming(chunks)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(cancel_early())


def test_timeout_bounds_a_call_that_blocks_its_thread(aws: FakeAWS) -> None:
    done = threading.Event()

    def block() -> AWSResponse:
        done.wait(5)
        return answered()

    aws.answer = block
    bedrock.warm()
    began = time.monotonic()

    failure = no_answer(request(timeout=0.2))

    assert failure.reason == "timeout"
    assert time.monotonic() - began < 1
    done.set()


class DrippingBedrock(BaseHTTPRequestHandler):
    """Sends a small piece of an answer every 50 ms, until the client hangs up."""

    protocol_version = "HTTP/1.1"
    hung_up = threading.Event()

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type", "application/vnd.amazon.eventstream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            self._write(START)
            while True:
                self._write(delta("a"))
                time.sleep(0.05)
        except OSError:
            self.close_connection = True
            self.hung_up.set()

    def _write(self, data: bytes) -> None:
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))

    def finish(self) -> None:
        """The client has hung up, so there's nothing to flush."""

    def log_message(self, format: str, *args: Any) -> None:
        pass


@pytest.fixture
def dripping(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A real connection to a local server, to see the socket being closed."""
    import boto3

    DrippingBedrock.hung_up.clear()
    server = HTTPServer(("127.0.0.1", 0), DrippingBedrock)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("AWS_ENDPOINT_URL_BEDROCK_RUNTIME", url)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    session = boto3.session.Session("dummy-id", "dummy-secret")
    monkeypatch.setattr(bedrock, "aws_session", lambda: session)
    yield
    server.shutdown()
    server.server_close()


@pytest.mark.usefixtures("dripping")
def test_timeout_bounds_a_stream_that_keeps_sending() -> None:
    bedrock.warm()
    began = time.monotonic()

    failure = no_answer(request(timeout=0.5), stream=True)

    assert failure.reason == "timeout"
    assert 0.5 <= time.monotonic() - began < 1.5
    # Closed, so Bedrock stops generating.
    assert DrippingBedrock.hung_up.wait(5)


@pytest.mark.usefixtures("aws")
def test_each_client_has_its_calls_own_read_timeout() -> None:
    configs: list[Any] = [
        bedrock.runtime_client(timeout).meta.config for timeout in (7, 8)
    ]

    assert [(c.connect_timeout, c.read_timeout) for c in configs] == [(3, 7), (3, 8)]


def test_calls_at_once_share_one_session(aws: FakeAWS) -> None:
    async def many() -> list[Reply]:
        sends = [bedrock.send(choice(), request(), stream=False) for _ in range(20)]
        return await asyncio.gather(*sends)

    assert len({reply.text for reply in asyncio.run(many())}) == 1
    assert len(aws.requests) == 20


def test_botocore_logs_no_content(
    aws: FakeAWS, caplog: pytest.LogCaptureFixture
) -> None:
    """At DEBUG, botocore logs every request and answer in full."""
    caplog.set_level(logging.DEBUG)
    logging.getLogger("botocore").setLevel(logging.NOTSET)
    aws.answer = lambda: answered('{"canary": 1}')

    send(request("canary", instructions="canary"))

    assert caplog.records
    assert "canary" not in caplog.text


@pytest.fixture
def loggers() -> Iterator[None]:
    """Puts back the levels of every logger a test changes."""
    names = ("", "botocore", "botocore.endpoint", "botocore.parsers")
    before = {name: logging.getLogger(name).level for name in names}
    yield
    for name, level in before.items():
        logging.getLogger(name).setLevel(level)


@pytest.mark.usefixtures("aws", "loggers")
@pytest.mark.parametrize(
    "root,own,expected",
    [
        ("DEBUG", "NOTSET", "INFO"),
        ("WARNING", "DEBUG", "INFO"),
        ("WARNING", "NOTSET", "WARNING"),
        ("INFO", "NOTSET", "INFO"),
        ("DEBUG", "ERROR", "ERROR"),
    ],
)
def test_botocore_is_only_ever_made_quieter(root: str, own: str, expected: str) -> None:
    logging.getLogger().setLevel(root)
    logging.getLogger("botocore").setLevel(own)

    bedrock.runtime_client(30)

    level = logging.getLogger("botocore").getEffectiveLevel()
    assert logging.getLevelName(level) == expected


@pytest.mark.usefixtures("aws", "loggers")
def test_a_botocore_logger_with_its_own_level_is_made_quieter_too() -> None:
    endpoint = logging.getLogger("botocore.endpoint")
    parsers = logging.getLogger("botocore.parsers")
    endpoint.setLevel(logging.DEBUG)
    parsers.setLevel(logging.ERROR)

    bedrock.runtime_client(30)

    assert (endpoint.level, parsers.level) == (logging.INFO, logging.ERROR)


class RecordingTracer(NoOpTracer):
    def __init__(self) -> None:
        self.spans: list[str] = []

    def start_span(self, name: str, *args: Any, **kwargs: Any) -> Span:
        self.spans.append(name)
        return super().start_span(name, *args, **kwargs)

    def start_as_current_span(self, name: str, *args: Any, **kwargs: Any) -> Any:
        self.spans.append(name)
        return super().start_as_current_span(name, *args, **kwargs)


class RecordingProvider(NoOpTracerProvider):
    def __init__(self) -> None:
        self.tracer = RecordingTracer()

    def get_tracer(self, *args: Any, **kwargs: Any) -> Tracer:
        return self.tracer


@both_ways
def test_an_apps_own_tracing_records_no_content(aws: FakeAWS, stream: bool) -> None:
    """By default pydantic-ai puts the prompt and the answer in its spans."""
    provider = RecordingProvider()
    aws.answer = whole_stream if stream else answered
    Agent.instrument_all(InstrumentationSettings(tracer_provider=provider))
    try:
        send(request(), stream=stream)
    finally:
        Agent.instrument_all(False)

    assert provider.tracer.spans == []


def test_warm_loads_the_slow_imports() -> None:
    code = (
        "import sys, os, hyperscale.ai as ai\n"
        "before = [m for m in ('boto3', 'pydantic_ai') if m in sys.modules]\n"
        "ai.warm()\n"
        "after = [m for m in ('boto3', 'pydantic_ai.models.bedrock') "
        "if m in sys.modules]\n"
        "print(before, after, os.environ['PYDANTIC_AI_NO_BANNER'],"
        " os.environ['PYDANTIC_AI_NO_VERSION_CHECK'])"
    )

    ran = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert ran.stdout.strip() == "[] ['boto3', 'pydantic_ai.models.bedrock'] 1 1"
    assert ran.stderr == ""


def test_warm_loads_the_credentials(aws: FakeAWS) -> None:
    """So the first call doesn't wait for a credentials endpoint."""
    loaded: list[bool] = []
    load: Any = aws.session.get_credentials
    get_credentials: Any = lambda: loaded.append(True) or load()  # noqa: E731
    aws.session.get_credentials = get_credentials

    bedrock.warm()

    assert loaded == [True]


@pytest.mark.parametrize("error", [None, NoCredentialsError()])
def test_warm_works_without_credentials(aws: FakeAWS, error: Exception | None) -> None:
    def get_credentials() -> Any:
        if error:
            raise error

    aws.session.get_credentials = get_credentials

    bedrock.warm()


FORK_DURING_WARM = """
import asyncio, os, sys, threading, time
from hyperscale.ai import bedrock
from tests.stubs import choice, FakeAWS

aws, warming = FakeAWS(), threading.Event()
bedrock.aws_session = lambda: aws.session
request = bedrock.Request("", ("hello",), {"type": "object"}, 100, 5)
asyncio.run(bedrock.send(choice(), request, stream=False))

def get_credentials():
    warming.set()
    time.sleep(60)

aws.session.get_credentials = get_credentials
threading.Thread(target=bedrock.warm, daemon=True).start()
warming.wait()
child = os.fork()
if child == 0:
    try:
        call = bedrock.send(choice(), request, stream=False)
        reply = asyncio.run(asyncio.wait_for(call, 5))
        os._exit(0 if reply.text else 1)
    except BaseException:
        os._exit(1)
sys.exit(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]))
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_process_forked_during_warm_can_still_make_a_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Looking up macOS's own proxy settings crashes a forked process.
    monkeypatch.setenv("NO_PROXY", "*")

    ran = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", FORK_DURING_WARM], timeout=30
    )

    assert ran.returncode == 0
