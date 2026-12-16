"""Reserve credits, call Bedrock once, then settle or cancel.

However a call ends, its reservation gets exactly one settle or one cancel: a
settle if the model answered, even when the answer is no use.

The errors raised to an app have no cause or context, because the original can
hold the model's answer or a request, and a logged traceback would show it.
"""

import asyncio
import json
import logging
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
from contextvars import copy_context
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
from functools import partial
from typing import Any
from typing import cast
from typing import overload
from typing import TYPE_CHECKING
from uuid import UUID

from asgiref.sync import sync_to_async

from hyperscale.ai import bedrock
from hyperscale.ai import config
from hyperscale.ai import credits
from hyperscale.ai import fakes
from hyperscale.ai.actions import Action
from hyperscale.ai.actions import MAX_TOKENS
from hyperscale.ai.bedrock import NoAnswer
from hyperscale.ai.bedrock import Reply
from hyperscale.ai.bedrock import Request
from hyperscale.ai.config import ModelChoice
from hyperscale.ai.content import clean
from hyperscale.ai.content import Part
from hyperscale.ai.credits import CreditServiceError
from hyperscale.ai.credits import Reservation
from hyperscale.ai.errors import AIUnavailable
from hyperscale.ai.errors import InsufficientCredits
from hyperscale.ai.errors import UnusableAnswer

if TYPE_CHECKING:
    from pydantic import BaseModel

type Prompt = str | Sequence[Part]
type Metadata = Mapping[str, int | str | UUID]
type Output = dict[str, Any] | type[BaseModel]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Call:
    """What an app asked for."""

    action: Action
    instructions: str = field(repr=False)
    prompt: tuple[Part, ...] = field(repr=False)  # with any blank text left out
    output: Output = field(repr=False)
    metadata: dict[str, int | str] = field(repr=False)  # as it is sent


# A reservation lasts ten minutes, and has to be settled within it.
MAX_TIMEOUT = 540

USABLE_STOPS = ("end_turn", "stop_sequence")
UNUSABLE_STOPS = {
    "max_tokens": "cut_off",
    "model_context_window_exceeded": "cut_off",
    "refusal": "refused",
    "content_filtered": "filtered",
    "guardrail_intervened": "filtered",
}


@overload
def run[M: BaseModel](
    action: Action,
    *,
    instructions: str,
    prompt: Prompt,
    output: type[M],
    parse: None = None,
    metadata: Metadata | None = None,
    timeout: float = 30,
) -> M: ...
@overload
def run(
    action: Action,
    *,
    instructions: str,
    prompt: Prompt,
    output: dict[str, Any],
    parse: None = None,
    metadata: Metadata | None = None,
    timeout: float = 30,
) -> dict[str, Any]: ...
@overload
def run[T](
    action: Action,
    *,
    instructions: str,
    prompt: Prompt,
    output: Output,
    parse: Callable[[Any], T],
    metadata: Metadata | None = None,
    timeout: float = 30,
) -> T: ...
def run(
    action: Action,
    *,
    instructions: str,
    prompt: Prompt,
    output: Output,
    parse: Callable[[Any], Any] | None = None,
    metadata: Metadata | None = None,
    timeout: float = 30,
) -> Any:
    """Ask a model for one answer.

    ``output`` is a pydantic model, or a JSON schema for a dict. ``parse``, if
    given, turns that into the result. It refuses an answer with ValueError, or
    with UnusableAnswer to give a reason of its own. Only the reason is kept.

    ``metadata`` goes to the credit service. ``timeout`` is in seconds and covers
    the whole model request, up to 540.

    Raises InsufficientCredits, AIUnavailable or UnusableAnswer, or ValueError
    for a prompt, metadata or timeout that can't be used.
    """
    _refuse_event_loop()
    choice = config.choose_model(action)
    request = build_request(
        action,
        instructions=instructions,
        prompt=prompt,
        output=output,
        timeout=timeout,
        metadata=metadata,
    )
    metered = _reserve(choice, request)
    # Kept here, as `asyncio.run` can be interrupted after the model answers.
    replies: list[Reply | NoAnswer] = []

    async def keep_reply() -> None:
        replies.append(await ask(choice, request, stream=False))

    try:
        asyncio.run(keep_reply())
    except asyncio.CancelledError:
        replies.append(NoAnswer("model_error", error_code="CancelledError"))
    except BaseException:  # such as KeyboardInterrupt
        replies.append(NoAnswer("cancelled"))
        metered.close(replies[0])
        raise
    reply = replies[0]
    metered.close(reply)
    if isinstance(reply, NoAnswer):
        raise AIUnavailable(reply.reason)
    return read(reply, output, parse)


@overload
async def arun[M: BaseModel](
    action: Action,
    *,
    instructions: str,
    prompt: Prompt,
    output: type[M],
    parse: None = None,
    metadata: Metadata | None = None,
    timeout: float = 30,
) -> M: ...
@overload
async def arun(
    action: Action,
    *,
    instructions: str,
    prompt: Prompt,
    output: dict[str, Any],
    parse: None = None,
    metadata: Metadata | None = None,
    timeout: float = 30,
) -> dict[str, Any]: ...
@overload
async def arun[T](
    action: Action,
    *,
    instructions: str,
    prompt: Prompt,
    output: Output,
    parse: Callable[[Any], T],
    metadata: Metadata | None = None,
    timeout: float = 30,
) -> T: ...
async def arun(
    action: Action,
    *,
    instructions: str,
    prompt: Prompt,
    output: Output,
    parse: Callable[[Any], Any] | None = None,
    metadata: Metadata | None = None,
    timeout: float = 30,
) -> Any:
    """`run` for async code. It streams, so a long answer keeps its connection.

    ``parse`` runs in a thread, so it may use the ORM. Cancelling this cancels
    the reservation too, unless the model has already answered.
    """
    choice = await asyncio.to_thread(config.choose_model, action)
    request = build_request(
        action,
        instructions=instructions,
        prompt=prompt,
        output=output,
        timeout=timeout,
        metadata=metadata,
    )
    reserving = _in_thread(partial(_reserve, choice, request))
    cancelled = await _finish(reserving)
    if cancelled:
        if not reserving.exception():
            undo = partial(reserving.result().cancel, NoAnswer("cancelled"))
            await _finish(_in_thread(undo))
        raise cancelled
    metered = reserving.result()

    asking = asyncio.create_task(ask(choice, request, stream=True))
    cancelled = await _finish(asking, stop=True)
    if not asking.cancelled() and not asking.exception():
        reply = asking.result()
    elif cancelled:
        reply = NoAnswer("cancelled")
    else:
        reply = NoAnswer("model_error", error_code="CancelledError")

    cancelled = await _finish(_in_thread(partial(metered.close, reply))) or cancelled
    if cancelled:
        raise cancelled
    if isinstance(reply, NoAnswer):
        raise AIUnavailable(reply.reason)
    return await sync_to_async(read)(reply, output, parse)


def build_request(
    action: Action,
    *,
    instructions: str,
    prompt: Prompt,
    output: Output,
    timeout: float,
    metadata: Metadata | None = None,
) -> Request:
    """What to send for an action. Raises ValueError if it can't be sent."""
    if not 0 < timeout <= MAX_TIMEOUT:
        raise ValueError(f"timeout must be above 0 and at most {MAX_TIMEOUT} seconds.")
    parts = clean(prompt)
    schema = output if isinstance(output, dict) else output.model_json_schema()
    if config.uses_fake():
        fakes.check_schema(schema)
    return Request(
        instructions=instructions,
        parts=parts,
        schema=schema,
        max_tokens=MAX_TOKENS[action.budget_tier],
        timeout=timeout,
        effort=action.effort,
        call=Call(action, instructions, parts, output, _clean_metadata(metadata)),
    )


def _clean_metadata(metadata: Metadata | None) -> dict[str, int | str]:
    """Metadata as JSON can hold it. Raises ValueError for what it can't."""
    # Typed Any, as a primary key is in Django: it may be anything at all.
    given: dict[Any, Any] = dict(metadata or {})
    cleaned: dict[str, int | str] = {}
    for key, value in given.items():
        if not isinstance(key, str):
            raise ValueError(f"The metadata key {key!r} isn't a str.")
        if not isinstance(value, int | str | UUID):
            raise ValueError(
                f"The metadata for {key!r} must be an int, a str or a UUID, "
                f"not {type(value).__name__}."
            )
        cleaned[key] = str(value) if isinstance(value, UUID) else value
    return cleaned


def _refuse_event_loop() -> None:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise RuntimeError("run() can't be used inside an event loop. Use `await arun()`.")


async def ask(
    choice: ModelChoice, request: Request, *, stream: bool
) -> Reply | NoAnswer:
    """Call the model, for no longer than the request's timeout."""
    try:
        async with asyncio.timeout(request.timeout):
            return await bedrock.send(choice, request, stream=stream)
    except NoAnswer as error:
        return error
    except TimeoutError:
        return NoAnswer("timeout")
    except Exception as error:
        # Its message may hold content.
        return NoAnswer("model_error", error_code=type(error).__name__)


def _in_thread[T](work: Callable[[], T]) -> asyncio.Future[T]:
    """Start blocking work. Not a task, so a loop that shuts down can't drop it."""
    loop = asyncio.get_running_loop()
    return loop.run_in_executor(None, copy_context().run, work)


async def _finish(
    future: asyncio.Future[Any], *, stop: bool = False
) -> asyncio.CancelledError | None:
    """Wait until ``future`` is done, even if this task is cancelled meanwhile.

    Returns the cancellation, for the caller to raise once the credits are dealt
    with. ``stop`` passes it on to ``future``, which may still finish normally.
    """
    cancelled = None
    while not future.done():
        try:
            await asyncio.wait([future])
        except asyncio.CancelledError as error:
            cancelled = error
            if stop:
                future.cancel()
    return cancelled


@dataclass(frozen=True)
class _Metered:
    """A reservation, and how to close it. Closing never raises an Exception."""

    reservation: Reservation
    facts: dict[str, str]  # for the logs

    def close(self, reply: Reply | NoAnswer) -> None:
        if isinstance(reply, NoAnswer):
            self.cancel(reply)
        else:
            self.settle(reply)

    def settle(self, reply: Reply) -> None:
        usage = asdict(reply.usage)
        model = self.facts["model"]
        try:
            credits.settle(
                self.reservation,
                provider_request_id=reply.request_id,
                provider_usage={"provider": "bedrock", "model": model, **usage},
            )
        except Exception as error:
            # The customer still gets the result. They may not have been
            # charged: a settle that landed but whose reply was lost has
            # charged them. The usage is logged to check the reservation.
            extra = self.facts | usage | _describe(error)
            logger.error("ai.settle_failed", extra=extra)
        else:
            logger.info("ai.call_settled", extra=self.facts | usage)

    def cancel(self, failure: NoAnswer) -> None:
        try:
            credits.cancel(self.reservation)
        except Exception as error:
            # The reservation will expire.
            logger.warning("ai.cancel_failed", extra=self.facts | _describe(error))
        logger.warning(
            "ai.call_failed",
            extra={
                **self.facts,
                "reason": failure.reason,
                "status": failure.status,
                "aws_request_id": failure.request_id,
                "error_code": failure.error_code,
                "aws_message": failure.aws_message[:500],
            },
        )


def _reserve(choice: ModelChoice, request: Request) -> _Metered:
    call = request.call
    assert call
    facts = {
        "action": call.action.name,
        "model": choice.model_id,
        "residency": choice.residency,
    }
    try:
        reservation = credits.reserve(
            operation=call.action.name,
            model_key=choice.model_key,
            pricing_tier=call.action.budget_tier,
            metadata=call.metadata,
        )
    except CreditServiceError as error:
        failure = error
    else:
        facts["reservation_id"] = reservation.reservation_id
        return _Metered(reservation, facts)
    if failure.status == 402:
        raise InsufficientCredits("insufficient_credits")
    logger.error("ai.reserve_failed", extra=facts | _describe(failure))
    raise AIUnavailable("credit_service")


def _describe(error: Exception) -> dict[str, Any]:
    if isinstance(error, CreditServiceError):
        return {
            "status": error.status,
            "error_code": error.code,
            "error_message": error.message,
        }
    return {"status": None, "error_code": type(error).__name__, "error_message": ""}


def read(reply: Reply, output: Output, parse: Callable[[Any], Any] | None) -> Any:
    """The result in an answer. Raises UnusableAnswer if it has none."""
    if reply.stop not in USABLE_STOPS:
        raise UnusableAnswer(UNUSABLE_STOPS.get(reply.stop, "invalid_output"))
    if not reply.text.strip():
        raise UnusableAnswer("empty")
    # The errors are raised outside each `except`, which would add a context.
    reason = "bad_json"
    try:
        value: object = json.loads(reply.text)
        reason = "invalid_output"
        if not isinstance(output, dict):
            value = output.model_validate_json(reply.text)
        elif not isinstance(value, dict):
            raise ValueError
        return parse(value) if parse else cast("object", value)
    except UnusableAnswer as error:
        reason = error.reason
    except ValueError, RecursionError:
        pass
    raise UnusableAnswer(reason)
