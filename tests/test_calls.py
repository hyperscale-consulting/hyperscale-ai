import asyncio
import logging
import threading
import time
from collections.abc import Awaitable
from collections.abc import Callable
from typing import Any

import pytest
from botocore.awsrequest import AWSResponse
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


def test_cancelled_at_every_step(credit: FakeCredits, model: FakeSend) -> None:
    """Cancel after each turn of the event loop in which the task could be."""

    async def scenario(turns: int) -> bool:
        task = asyncio.create_task(
            arun(action(), instructions="", prompt="a", output=SCHEMA)
        )
        for _ in range(turns):
            await asyncio.sleep(0.0005)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            return True
        return False

    model.before = lambda: asyncio.sleep(0.002)
    for turns in range(40):
        credit.calls.clear()
        cancelled = asyncio.run(scenario(turns))
        assert credit.names in ([], ["reserve", "cancel"], ["reserve", "settle"])
        if not cancelled:
            assert credit.names == ["reserve", "settle"]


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
