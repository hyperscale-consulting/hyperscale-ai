import asyncio
import json
import logging
import threading
import time
import traceback
import uuid
from collections.abc import Awaitable
from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from botocore.awsrequest import AWSResponse
from botocore.credentials import DeferredRefreshableCredentials
from django.db import connection
from pydantic import BaseModel
from pydantic import field_validator

from hyperscale.ai import Action
from hyperscale.ai import AIError
from hyperscale.ai import AIUnavailable
from hyperscale.ai import arun
from hyperscale.ai import bedrock
from hyperscale.ai import config
from hyperscale.ai import Image
from hyperscale.ai import InsufficientCredits
from hyperscale.ai import run
from hyperscale.ai import UnusableAnswer
from hyperscale.ai.bedrock import NoAnswer
from hyperscale.ai.bedrock import Reply
from hyperscale.ai.bedrock import Request
from hyperscale.ai.bedrock import Usage
from hyperscale.ai.config import ModelChoice
from tests.stubs import action
from tests.stubs import answered
from tests.stubs import BAD_METADATA
from tests.stubs import choice
from tests.stubs import delta
from tests.stubs import FakeAWS
from tests.stubs import FakeCredits
from tests.stubs import METADATA
from tests.stubs import START
from tests.stubs import stopped
from tests.stubs import streamed

SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
CANARY = "canary-content"


class Answer(BaseModel):
    ok: bool

    @field_validator("ok")
    @classmethod
    def _must_be_true(cls, value: bool) -> bool:
        if not value:
            raise ValueError("not ok")
        return value


class FakeSend:
    """Stands in for `bedrock.send`."""

    def __init__(self) -> None:
        self.calls: list[tuple[ModelChoice, Request, bool]] = []
        self.text = '{"ok": true}'
        self.stop = "end_turn"
        self.before: Callable[[], Awaitable[object]] | None = None
        self.error: BaseException | None = None

    async def __call__(
        self, choice: ModelChoice, request: Request, *, stream: bool
    ) -> Reply:
        self.calls.append((choice, request, stream))
        if self.before:
            await self.before()
        if self.error:
            raise self.error
        return Reply(self.text, self.stop, Usage(110, 5, 70, 30), "aws-request-1")


@pytest.fixture(autouse=True)
def choices(monkeypatch: pytest.MonkeyPatch) -> list[Action]:
    """Every action gets the same model. Returns the actions that asked."""
    asked: list[Action] = []

    def choose_model(action: Action) -> ModelChoice:
        asked.append(action)
        return choice()

    monkeypatch.setattr(config, "choose_model", choose_model)
    return asked


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> FakeSend:
    fake = FakeSend()
    monkeypatch.setattr(bedrock, "send", fake)
    return fake


@pytest.fixture(autouse=True)
def credit(credit_service: FakeCredits) -> FakeCredits:
    return credit_service


def call(how: str, **options: Any) -> Any:
    known: dict[str, Any] = {
        "instructions": "Be brief.",
        "prompt": "hello",
        "output": SCHEMA,
    }
    given = options.pop("action", None) or action()
    if how == "run":
        return run(given, **known | options)
    return asyncio.run(arun(given, **known | options))


def failure[E: BaseException](kind: type[E], how: str, **options: Any) -> E:
    with pytest.raises(kind) as caught:
        call(how, **options)
    return caught.value


def logged(caplog: pytest.LogCaptureFixture, name: str) -> dict[str, Any]:
    [record] = [r for r in caplog.records if r.message == name]
    standard = vars(logging.makeLogRecord({})).keys() | {"message", "asctime"}
    extra = {k: v for k, v in vars(record).items() if k not in standard}
    return {"level": record.levelname, **extra}


both = pytest.mark.parametrize("how", ["run", "arun"])


@both
def test_reserves_then_settles(
    credit: FakeCredits,
    model: FakeSend,
    choices: list[Action],
    caplog: pytest.LogCaptureFixture,
    how: str,
) -> None:
    caplog.set_level(logging.INFO)

    result = call(how, action=action(effort="high"), metadata={"user_id": 1})

    assert result == {"ok": True}
    assert credit.names == ["reserve", "settle"]
    assert credit.body("reserve") == {
        "operation": "draft",
        "model_key": "bedrock:global.anthropic.claude-sonnet-5-5",
        "pricing_tier": "small",
        "metadata": {"user_id": 1},
    }
    assert credit.body("settle") == {
        "provider_request_id": "aws-request-1",
        "provider_usage": {
            "provider": "bedrock",
            "model": "global.anthropic.claude-sonnet-5-5",
            "input_tokens": 110,
            "output_tokens": 5,
            "cache_read_tokens": 70,
            "cache_write_tokens": 30,
        },
    }
    [(chosen, request, stream)] = model.calls
    assert len(choices) == 1
    assert chosen == choice()
    assert request == Request(
        instructions="Be brief.",
        parts=("hello",),
        schema=SCHEMA,
        max_tokens=4000,
        timeout=30,
        effort="high",
    )
    assert stream is (how == "arun")
    assert logged(caplog, "ai.call_settled") == {
        "level": "INFO",
        "action": "draft",
        "model": "global.anthropic.claude-sonnet-5-5",
        "residency": "global",
        "reservation_id": "res-1",
        "input_tokens": 110,
        "output_tokens": 5,
        "cache_read_tokens": 70,
        "cache_write_tokens": 30,
    }


@both
def test_metadata_is_optional(credit: FakeCredits, model: FakeSend, how: str) -> None:
    call(how)

    assert credit.body("reserve")["metadata"] == {}


@both
def test_metadata_is_sent_as_json(
    credit: FakeCredits, model: FakeSend, how: str
) -> None:
    pk = uuid.uuid4()

    call(how, metadata={"user_id": pk, "object_id": 7, "kind": "draft"})

    body = json.loads(json.dumps(credit.body("reserve")))
    assert body["metadata"] == {"user_id": str(pk), "object_id": 7, "kind": "draft"}


@both
@pytest.mark.parametrize("metadata", BAD_METADATA)
def test_bad_metadata_is_refused_before_reserving(
    credit: FakeCredits, model: FakeSend, how: str, metadata: Any
) -> None:
    error = failure(ValueError, how, metadata=metadata)

    assert "'object_id'" in str(error)
    assert "canary" not in str(error)
    assert (credit.calls, model.calls) == ([], [])


@both
def test_metadata_keys_are_strings(credit: FakeCredits, how: str) -> None:
    metadata: Any = {7: "canary"}

    error = failure(ValueError, how, metadata=metadata)

    assert "7" in str(error) and "canary" not in str(error)
    assert credit.calls == []


@both
def test_output(model: FakeSend, how: str) -> None:
    def seen(value: object) -> list[object]:
        return [value]

    assert call(how) == {"ok": True}
    assert call(how, parse=seen) == [{"ok": True}]
    assert call(how, output=Answer) == Answer(ok=True)
    assert call(how, output=Answer, parse=seen) == [Answer(ok=True)]
    assert model.calls[-1][1].schema == Answer.model_json_schema()


def test_types(model: FakeSend) -> None:
    """Pyright checks the annotations. `run` and `arun` have the same overloads."""

    def is_ok(answer: Answer) -> bool:
        return answer.ok

    async def view() -> None:
        draft = action()
        a: Answer = await arun(draft, instructions="", prompt="a", output=Answer)
        b: dict[str, Any] = await arun(
            draft, instructions="", prompt="a", output=SCHEMA
        )
        c: bool = await arun(
            draft, instructions="", prompt="a", output=Answer, parse=is_ok
        )
        assert (a, b, c) == (Answer(ok=True), {"ok": True}, True)

    draft = action()
    a: Answer = run(draft, instructions="", prompt="a", output=Answer)
    b: dict[str, Any] = run(draft, instructions="", prompt="a", output=SCHEMA)
    c: bool = run(draft, instructions="", prompt="a", output=Answer, parse=is_ok)
    assert (a, b, c) == (Answer(ok=True), {"ok": True}, True)
    asyncio.run(view())


def refuse_value(value: Any) -> None:
    raise ValueError(f"bad: {value}")


def refuse_answer(value: Any) -> None:
    raise UnusableAnswer("no_drafts")


def refuse_number(value: Any) -> None:
    try:
        int(value["a"])
    except ValueError:
        raise UnusableAnswer("bad_number")  # noqa: B904


@both
@pytest.mark.parametrize(
    "stop,text,options,reason",
    [
        ("max_tokens", '{"ok": tr', {}, "cut_off"),
        ("max_tokens", '{"ok": true}', {}, "cut_off"),
        ("model_context_window_exceeded", "", {}, "cut_off"),
        ("refusal", "", {}, "refused"),
        ("content_filtered", "", {}, "filtered"),
        ("guardrail_intervened", "Sorry.", {}, "filtered"),
        ("tool_use", "{}", {}, "invalid_output"),
        ("something_new", "{}", {}, "invalid_output"),
        ("end_turn", "", {}, "empty"),
        ("end_turn", " \n", {}, "empty"),
        ("end_turn", f"{CANARY} {{", {}, "bad_json"),
        ("end_turn", f"{CANARY} {{", {"output": Answer}, "bad_json"),
        ("end_turn", "[" * 100_000, {}, "bad_json"),
        ("end_turn", f'["{CANARY}"]', {}, "invalid_output"),
        ("end_turn", f'{{"ok": "{CANARY}"}}', {"output": Answer}, "invalid_output"),
        ("end_turn", '{"ok": false}', {"output": Answer}, "invalid_output"),
        ("end_turn", f'{{"a": "{CANARY}"}}', {"parse": refuse_value}, "invalid_output"),
        ("end_turn", "{}", {"parse": refuse_answer}, "no_drafts"),
        ("end_turn", f'{{"a": "{CANARY}"}}', {"parse": refuse_number}, "bad_number"),
    ],
)
def test_unusable_answers_are_charged(
    credit: FakeCredits,
    model: FakeSend,
    how: str,
    stop: str,
    text: str,
    options: dict[str, Any],
    reason: str,
) -> None:
    model.stop, model.text = stop, text

    error = failure(UnusableAnswer, how, **options)

    assert (error.reason, error.consumed) == (reason, True)
    assert credit.names == ["reserve", "settle"]
    # A JSONDecodeError or ValidationError holds the answer, and a traceback
    # would show it.
    assert error.__cause__ is None and error.__context__ is None
    assert CANARY not in "".join(traceback.format_exception(error))


def test_a_stop_sequence_is_a_usable_end(model: FakeSend) -> None:
    model.stop = "stop_sequence"

    assert call("run") == {"ok": True}


@both
@pytest.mark.parametrize(
    "error,reason,extra",
    [
        (
            NoAnswer(
                "model_error",
                status=403,
                request_id="aws-request-1",
                error_code="AccessDeniedException",
                aws_message="x" * 600,
            ),
            "model_error",
            {
                "status": 403,
                "aws_request_id": "aws-request-1",
                "error_code": "AccessDeniedException",
                "aws_message": "x" * 500,
            },
        ),
        (NoAnswer("timeout"), "timeout", {}),
        (TimeoutError(), "timeout", {}),
        (RuntimeError(CANARY), "model_error", {"error_code": "RuntimeError"}),
        (
            asyncio.CancelledError(),
            "model_error",
            {"error_code": "CancelledError"},
        ),
    ],
    ids=["refused", "timeout", "TimeoutError", "unexpected", "cancelled itself"],
)
def test_no_answer_is_not_charged(
    credit: FakeCredits,
    model: FakeSend,
    caplog: pytest.LogCaptureFixture,
    how: str,
    error: BaseException,
    reason: str,
    extra: dict[str, Any],
) -> None:
    model.error = error

    unavailable = failure(AIUnavailable, how)

    assert (unavailable.reason, unavailable.consumed) == (reason, False)
    assert unavailable.__cause__ is None and unavailable.__context__ is None
    assert credit.names == ["reserve", "cancel"]
    assert logged(caplog, "ai.call_failed") == {
        "level": "WARNING",
        "action": "draft",
        "model": "global.anthropic.claude-sonnet-5-5",
        "residency": "global",
        "reservation_id": "res-1",
        "reason": reason,
        "status": None,
        "aws_request_id": None,
        "error_code": None,
        "aws_message": "",
        **extra,
    }
    assert CANARY not in caplog.text


@both
@pytest.mark.parametrize(
    "model_id",
    ["global.amazon.nova-2-lite-v1:0", "global.openai.gpt-4o"],
    ids=["no native output", "not on Converse"],
)
def test_a_model_that_cannot_be_used_is_named_as_the_problem(
    credit: FakeCredits,
    aws: FakeAWS,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    how: str,
    model_id: str,
) -> None:

    def choose_model(action: Action) -> ModelChoice:
        return choice(model_id=model_id)

    monkeypatch.setattr(config, "choose_model", choose_model)

    assert failure(AIUnavailable, how).reason == "model_error"

    record = logged(caplog, "ai.call_failed")
    assert record["error_code"] == "unsupported_model"
    assert record["model"] == model_id
    assert credit.names == ["reserve", "cancel"]
    assert aws.requests == []


@both
def test_a_failed_cancel_is_logged(
    credit: FakeCredits, model: FakeSend, caplog: pytest.LogCaptureFixture, how: str
) -> None:
    model.error = NoAnswer("model_error")
    credit.broken.add("cancel")

    assert failure(AIUnavailable, how).reason == "model_error"
    record = logged(caplog, "ai.cancel_failed")
    assert (record["level"], record["reservation_id"]) == ("WARNING", "res-1")
    assert record["error_code"] == "transport_error"


@both
def test_timeout_bounds_the_whole_call(
    credit: FakeCredits, model: FakeSend, how: str
) -> None:
    model.before = lambda: asyncio.sleep(5)
    began = time.monotonic()

    assert failure(AIUnavailable, how, timeout=0.2).reason == "timeout"
    assert time.monotonic() - began < 1
    assert credit.names == ["reserve", "cancel"]


@both
def test_timeout_bounds_a_boto_call_that_blocks_its_thread(
    credit: FakeCredits, aws: FakeAWS, how: str
) -> None:
    def block() -> AWSResponse:
        time.sleep(3)
        return answered()

    aws.answer = block
    bedrock.warm()
    began = time.monotonic()

    assert failure(AIUnavailable, how, timeout=0.2).reason == "timeout"
    assert time.monotonic() - began < 1
    assert credit.names == ["reserve", "cancel"]


class SlowSession:
    """Holds each client up, as a slow credentials endpoint does."""

    def __init__(self, aws: FakeAWS, monkeypatch: pytest.MonkeyPatch) -> None:
        self.reached = threading.Event()
        self.release = threading.Event()
        self.made: list[Any] = []
        self.closed: list[Any] = []
        session: Any = aws.session
        self._make = session.client
        monkeypatch.setattr(aws.session, "client", self._client)

    def _client(self, *args: Any, **kwargs: Any) -> Any:
        self.reached.set()
        self.release.wait(3)
        client = self._make(*args, **kwargs)
        close = client.close

        def note_close() -> None:
            self.closed.append(client)
            close()

        client.close = note_close
        self.made.append(client)
        return client

    def let_go(self) -> None:
        self.release.set()
        wait_for_abandoned_threads()


def wait_for_abandoned_threads() -> None:
    """Or they would carry on after the fixtures are undone, with the real AWS."""
    for thread in threading.enumerate():
        if thread.name.startswith("AnyIO"):
            thread.join(5)
            assert not thread.is_alive()


def seconds_to_time_out(how: str) -> float:
    began = time.monotonic()
    assert failure(AIUnavailable, how, timeout=0.2).reason == "timeout"
    return time.monotonic() - began


@both
def test_timeout_bounds_making_a_client(
    credit: FakeCredits, aws: FakeAWS, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    slow = SlowSession(aws, monkeypatch)
    bedrock.warm()

    assert seconds_to_time_out(how) < 1

    assert credit.names == ["reserve", "cancel"]
    slow.let_go()
    assert len(slow.made) == 1
    assert slow.closed == slow.made
    assert aws.requests == []


@both
def test_timeout_bounds_waiting_for_another_calls_client(
    credit: FakeCredits, aws: FakeAWS, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    slow = SlowSession(aws, monkeypatch)
    bedrock.warm()

    with ThreadPoolExecutor(4) as pool:
        times = list(pool.map(seconds_to_time_out, [how] * 4))

    assert max(times) < 1
    assert sorted(credit.names) == ["cancel"] * 4 + ["reserve"] * 4
    slow.let_go()
    # The three that were waiting gave up, so only one client was ever made.
    assert len(slow.made) == 1
    assert slow.closed == slow.made
    assert aws.requests == []


def test_a_client_made_just_as_the_call_is_cancelled_is_closed(
    credit: FakeCredits, aws: FakeAWS, monkeypatch: pytest.MonkeyPatch
) -> None:
    slow = SlowSession(aws, monkeypatch)
    bedrock.warm()

    async def scenario() -> None:
        task = asyncio.create_task(
            arun(action(), instructions="", prompt="a", output=SCHEMA)
        )
        assert await asyncio.to_thread(slow.reached.wait, 5)
        slow.release.set()
        # Block the loop, so it can't see the client before the cancellation.
        while not slow.made:
            time.sleep(0.01)
        time.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())

    assert credit.names == ["reserve", "cancel"]
    assert (slow.closed, aws.requests) == (slow.made, [])


@both
@pytest.mark.usefixtures("aws")
def test_timeout_bounds_the_slow_imports(
    credit: FakeCredits, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    release = threading.Event()

    def import_module(name: str) -> None:
        release.wait(3)

    monkeypatch.setattr(bedrock, "import_module", import_module)

    assert seconds_to_time_out(how) < 1

    assert credit.names == ["reserve", "cancel"]
    release.set()
    wait_for_abandoned_threads()


@both
def test_a_request_that_is_signed_too_late_is_not_sent(
    credit: FakeCredits, aws: FakeAWS, how: str
) -> None:
    """Its credentials took longer to refresh than the call had left."""
    refreshing, refreshed = threading.Event(), threading.Event()

    def refresh() -> dict[str, str]:
        refreshing.set()
        assert refreshed.wait(5)
        return {
            "access_key": "dummy-id",
            "secret_key": "dummy-secret",
            "token": "dummy-token",
            "expiry_time": "2100-01-01T00:00:00Z",
        }

    session: Any = aws.session
    session._session._credentials = DeferredRefreshableCredentials(refresh, "test")
    bedrock.warm()

    assert seconds_to_time_out(how) < 1

    assert refreshing.is_set()
    assert credit.names == ["reserve", "cancel"]
    refreshed.set()
    wait_for_abandoned_threads()
    assert aws.requests == []


@both
@pytest.mark.parametrize("seconds", [0, -1, 540.1, float("nan"), float("inf")])
def test_a_timeout_that_outlasts_the_reservation_is_refused(
    credit: FakeCredits, model: FakeSend, how: str, seconds: float
) -> None:
    failure(ValueError, how, timeout=seconds)

    assert credit.calls == []


def test_the_longest_timeout(model: FakeSend) -> None:
    call("run", timeout=540)

    assert model.calls[0][1].timeout == 540


@both
@pytest.mark.parametrize(
    "prompt", ["  ", [Image(bytes(3_750_001), "image/png")]], ids=["blank", "too big"]
)
def test_a_bad_prompt_is_refused_before_reserving(
    credit: FakeCredits, model: FakeSend, how: str, prompt: Any
) -> None:
    failure(ValueError, how, prompt=prompt)

    assert (credit.calls, model.calls) == ([], [])


@both
def test_an_invalid_action_is_refused_before_reserving(
    credit: FakeCredits, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    def refuse(action: Action) -> ModelChoice:
        raise AIUnavailable("invalid_action")

    monkeypatch.setattr(config, "choose_model", refuse)

    error = failure(AIUnavailable, how, action=action(budget_tier="huge"))

    assert error.reason == "invalid_action"
    assert credit.calls == []


@both
def test_402_is_insufficient_credits(
    credit: FakeCredits, model: FakeSend, how: str
) -> None:
    credit.refusals["reserve"] = (402, "insufficient_credits")

    error = failure(InsufficientCredits, how)

    assert error.reason == "insufficient_credits"
    assert (credit.names, model.calls) == (["reserve"], [])


@both
@pytest.mark.parametrize("status", [None, 401, 409, 500])
def test_other_credit_errors_are_unavailable(
    credit: FakeCredits,
    model: FakeSend,
    caplog: pytest.LogCaptureFixture,
    how: str,
    status: int | None,
) -> None:
    if status is None:
        credit.broken.add("reserve")
    else:
        credit.refusals["reserve"] = (status, "a_code")

    error = failure(AIUnavailable, how)

    assert error.reason == "credit_service"
    # A connection error holds the request, and so the API key.
    assert error.__cause__ is None and error.__context__ is None
    assert (credit.names, model.calls) == (["reserve"], [])
    record = logged(caplog, "ai.reserve_failed")
    assert (record["level"], record["status"]) == ("ERROR", status)
    assert record["error_code"] == ("a_code" if status else "transport_error")


@both
def test_failed_settle_still_returns_the_result(
    credit: FakeCredits, model: FakeSend, caplog: pytest.LogCaptureFixture, how: str
) -> None:
    credit.refusals["settle"] = (409, "already_settled")

    assert call(how) == {"ok": True}
    assert credit.names == ["reserve", "settle"]
    record = logged(caplog, "ai.settle_failed")
    assert (record["level"], record["reservation_id"]) == ("ERROR", "res-1")
    assert (record["status"], record["error_code"]) == (409, "already_settled")
    # Enough to work out a missed charge, and still no content.
    assert (record["input_tokens"], record["output_tokens"]) == (110, 5)
    assert record["cache_read_tokens"] == 70
    assert CANARY not in caplog.text


@both
def test_a_bug_in_the_credit_client_still_returns_the_result(
    credit: FakeCredits, model: FakeSend, caplog: pytest.LogCaptureFixture, how: str
) -> None:
    def bug() -> None:
        raise KeyError(CANARY)

    credit.during["settle"] = bug

    assert call(how) == {"ok": True}
    assert logged(caplog, "ai.settle_failed")["error_code"] == "KeyError"
    assert CANARY not in caplog.text


@both
def test_a_bug_in_parse_settles_and_re_raises(
    credit: FakeCredits, model: FakeSend, how: str
) -> None:
    def parse(value: dict[str, Any]) -> object:
        return value["missing"]

    failure(KeyError, how, parse=parse)

    assert credit.names == ["reserve", "settle"]


@both
@pytest.mark.django_db(transaction=True)
def test_parse_may_use_the_database(model: FakeSend, how: str) -> None:
    def parse(value: object) -> object:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 7")
            return cursor.fetchone()

    assert call(how, parse=parse) == (7,)


def test_run_inside_an_event_loop_says_use_arun(
    credit: FakeCredits, model: FakeSend
) -> None:
    async def view() -> None:
        call("run")

    with pytest.raises(RuntimeError, match="arun"):
        asyncio.run(view())

    assert (credit.calls, model.calls) == ([], [])


def test_run_stopped_from_the_keyboard_cancels(
    credit: FakeCredits, model: FakeSend
) -> None:
    model.error = KeyboardInterrupt()

    failure(KeyboardInterrupt, "run")

    assert credit.names == ["reserve", "cancel"]


@pytest.mark.parametrize(
    "error,closed", [(None, "settle"), (NoAnswer("model_error"), "cancel")]
)
def test_run_stopped_after_the_model_answered(
    credit: FakeCredits,
    model: FakeSend,
    monkeypatch: pytest.MonkeyPatch,
    error: NoAnswer | None,
    closed: str,
) -> None:
    """Stopped while `asyncio.run` tidies up, the answer is still paid for."""
    close = asyncio.Runner.close

    def interrupted(runner: asyncio.Runner) -> None:
        close(runner)
        raise KeyboardInterrupt

    monkeypatch.setattr(asyncio.Runner, "close", interrupted)
    model.error = error

    failure(KeyboardInterrupt, "run")

    assert credit.names == ["reserve", closed]


def test_run_works_again_in_a_new_loop_and_in_threads(
    credit: FakeCredits, aws: FakeAWS
) -> None:
    results: list[object] = []
    threads = [
        threading.Thread(target=lambda: results.append(call("run"))) for _ in range(8)
    ]

    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    results.append(call("run"))

    assert results == [{"ok": True}] * 9
    assert sorted(credit.names) == ["reserve"] * 9 + ["settle"] * 9


def test_the_event_loop_is_never_blocked(
    credit: FakeCredits, model: FakeSend, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Choosing a model, each credit call and `parse` all run in threads."""
    threads: list[int] = []

    def note(*args: object) -> None:
        threads.append(threading.get_ident())

    def choose_model(action: Action) -> ModelChoice:
        note()
        return choice()

    monkeypatch.setattr(config, "choose_model", choose_model)
    credit.during = {"reserve": note, "settle": note}

    async def view() -> int:
        await arun(
            action(), instructions="", prompt="a", output=SCHEMA, parse=lambda _: note()
        )
        return threading.get_ident()

    loop_thread = asyncio.run(view())

    assert len(threads) == 4
    assert loop_thread not in threads


# Cancelling `arun`


class Gate:
    """Holds a credit call open until the test has cancelled the task."""

    def __init__(self) -> None:
        self.reached = threading.Event()
        self.open = threading.Event()

    def __call__(self) -> None:
        self.reached.set()
        assert self.open.wait(5)


async def cancel_at(gate: Gate, *, times: int = 1) -> AIError | None:
    """Cancel an `arun` that is held at `gate`, then let it go on."""
    task = asyncio.create_task(
        arun(action(), instructions="", prompt="a", output=SCHEMA)
    )
    assert await asyncio.to_thread(gate.reached.wait, 5)
    for _ in range(times):
        task.cancel()
        await asyncio.sleep(0.01)
    assert not task.done()
    gate.open.set()
    try:
        await task
    except asyncio.CancelledError:
        assert task.cancelled()
        return None
    except AIError as error:
        return error
    raise AssertionError("the cancellation was lost")


@pytest.mark.parametrize("times", [1, 3])
def test_cancelled_while_reserving(
    credit: FakeCredits, model: FakeSend, times: int
) -> None:
    """The reservation is made after the task is cancelled, so it's undone."""
    gate = credit.during["reserve"] = Gate()

    assert asyncio.run(cancel_at(gate, times=times)) is None
    assert (credit.names, model.calls) == (["reserve", "cancel"], [])


def test_cancelled_while_a_reservation_is_refused(
    credit: FakeCredits, model: FakeSend
) -> None:
    gate = credit.during["reserve"] = Gate()
    credit.refusals["reserve"] = (402, "insufficient_credits")

    assert asyncio.run(cancel_at(gate)) is None
    assert (credit.names, model.calls) == (["reserve"], [])


@pytest.mark.parametrize("times", [1, 3])
def test_cancelled_while_settling(
    credit: FakeCredits, model: FakeSend, times: int
) -> None:
    """The model answered, so it's paid for."""
    gate = credit.during["settle"] = Gate()

    assert asyncio.run(cancel_at(gate, times=times)) is None
    assert credit.names == ["reserve", "settle"]


def test_cancelled_while_cancelling(credit: FakeCredits, model: FakeSend) -> None:
    gate = credit.during["cancel"] = Gate()
    model.error = NoAnswer("model_error")

    assert asyncio.run(cancel_at(gate)) is None
    assert credit.names == ["reserve", "cancel"]


def cancel_in_the_model(model: FakeSend) -> None:
    async def scenario() -> None:
        asked = asyncio.Event()

        async def wait() -> None:
            asked.set()
            await asyncio.sleep(5)

        model.before = wait
        task = asyncio.create_task(
            arun(action(), instructions="", prompt="a", output=SCHEMA)
        )
        await asked.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())


def test_cancelled_while_the_model_works(
    credit: FakeCredits, model: FakeSend, caplog: pytest.LogCaptureFixture
) -> None:
    cancel_in_the_model(model)

    assert credit.names == ["reserve", "cancel"]
    assert logged(caplog, "ai.call_failed")["reason"] == "cancelled"


def test_cancelled_just_after_the_model_answered(
    credit: FakeCredits, model: FakeSend
) -> None:
    """The answer arrives as the task is cancelled. It's still paid for."""

    async def scenario() -> None:
        asked = asyncio.Event()

        async def finish_anyway() -> None:
            asked.set()
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                pass

        model.before = finish_anyway
        task = asyncio.create_task(
            arun(action(), instructions="", prompt="a", output=SCHEMA)
        )
        await asked.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())

    assert credit.names == ["reserve", "settle"]


class InlineExecutor(ThreadPoolExecutor):
    """Does its work at once, so a call takes the same turns every time."""

    def submit[**P, T](
        self, fn: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
    ) -> Future[T]:
        done: Future[T] = Future()
        done.set_result(fn(*args, **kwargs))
        return done


def test_cancelled_at_every_step(credit: FakeCredits, model: FakeSend) -> None:
    """Cancel at each turn of the event loop up to the settle, and beyond it."""

    async def three_turns() -> None:
        for _ in range(3):
            await asyncio.sleep(0)

    async def scenario(turns: int) -> None:
        asyncio.get_running_loop().set_default_executor(InlineExecutor())
        task = asyncio.create_task(
            arun(action(), instructions="", prompt="a", output=SCHEMA)
        )
        for _ in range(turns):
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    model.before = three_turns
    outcomes: list[list[str]] = []
    while outcomes.count(["reserve", "settle"]) < 2:
        credit.calls.clear()
        asyncio.run(scenario(turns=len(outcomes)))
        outcomes.append(credit.names)
        assert len(outcomes) < 100

    nothing, undone, paid = [], ["reserve", "cancel"], ["reserve", "settle"]
    assert [outcomes[0], outcomes[-1]] == [nothing, paid]
    # Each kind, and in the order that the steps come.
    order = [nothing, undone, paid]
    steps = [order.index(outcome) for outcome in outcomes]
    assert set(steps) == {0, 1, 2}
    assert steps == sorted(steps)


def test_a_loop_that_shuts_down_still_cancels(
    credit: FakeCredits, model: FakeSend
) -> None:
    """`asyncio.run` cancels every task that is left, ours and its own alike."""

    async def leave_it_running() -> None:
        asked = asyncio.Event()

        async def wait() -> None:
            asked.set()
            await asyncio.sleep(5)

        model.before = wait
        tasks.append(
            asyncio.create_task(
                arun(action(), instructions="", prompt="a", output=SCHEMA)
            )
        )
        await asked.wait()

    tasks: list[asyncio.Task[Any]] = []
    asyncio.run(leave_it_running())

    assert tasks[0].cancelled()
    assert credit.names == ["reserve", "cancel"]


@both
@pytest.mark.parametrize("text", [f'{{"a": "{CANARY}"}}', CANARY])
def test_logs_hold_no_content(
    credit: FakeCredits,
    aws: FakeAWS,
    caplog: pytest.LogCaptureFixture,
    how: str,
    text: str,
) -> None:
    caplog.set_level(logging.DEBUG)
    logging.getLogger("botocore").setLevel(logging.NOTSET)
    aws.answer = lambda: (
        answered(text)
        if how == "run"
        else streamed(START, delta(text), stopped(), METADATA)
    )

    try:
        call(how, instructions=CANARY, prompt=[CANARY, Image(b"canary", "image/png")])
    except AIError:
        pass

    assert [r for r in caplog.records if r.name.startswith("hyperscale.ai")]
    for record in caplog.records:
        assert "canary" not in str(vars(record))
