"""One request to Bedrock. Knows nothing about credits.

boto3 and pydantic-ai are slow to import, so they load on first use.
"""

import asyncio
import logging
import os
import threading
from contextlib import suppress
from dataclasses import dataclass
from dataclasses import field
from functools import cache
from importlib import import_module
from typing import Any
from typing import TYPE_CHECKING

from hyperscale.ai import config
from hyperscale.ai.actions import Effort
from hyperscale.ai.config import ModelChoice
from hyperscale.ai.content import CachePoint
from hyperscale.ai.content import Part

if TYPE_CHECKING:
    from boto3.session import Session
    from mypy_boto3_bedrock_runtime import BedrockRuntimeClient
    from pydantic_ai.exceptions import ModelAPIError
    from pydantic_ai.messages import ModelMessage
    from pydantic_ai.messages import ModelResponse
    from pydantic_ai.models import ModelRequestParameters
    from pydantic_ai.models.bedrock import BedrockConverseModel
    from pydantic_ai.models.bedrock import BedrockModelSettings

    from hyperscale.ai.calls import Call

# pydantic-ai reads these when it loads.
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")

CONNECT_TIMEOUT = 3
# The central setting names a model that can't do what we ask of every model.
UNSUPPORTED = "unsupported_model"


@dataclass(frozen=True)
class Request:
    instructions: str = field(repr=False)
    parts: tuple[Part, ...] = field(repr=False)
    schema: dict[str, Any] = field(repr=False)
    max_tokens: int
    timeout: float
    effort: Effort | None = None  # beats the central setting's
    # Not sent. The credit service and the fakes need it.
    call: Call | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class Usage:
    input_tokens: int  # including the cached ones
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int


@dataclass(frozen=True)
class Reply:
    text: str = field(repr=False)
    stop: str  # Bedrock's own stopReason
    usage: Usage
    request_id: str


class NoAnswer(Exception):
    """The model gave no answer, or only part of one."""

    def __init__(
        self,
        reason: str,
        *,
        status: int | None = None,
        request_id: str | None = None,
        error_code: str | None = None,
        aws_message: str = "",
    ) -> None:
        super().__init__(reason)
        self.reason = reason
        self.status = status
        self.request_id = request_id
        self.error_code = error_code
        self.aws_message = aws_message


def warm() -> None:
    """Load boto3, pydantic-ai and the AWS credentials now.

    Otherwise the first call does, out of its own timeout, and that can take
    seconds. It does nothing about credentials that can't be loaded, or when
    the app's development fake is in use.
    """
    if config.uses_fake():
        return
    with _making_a_client:
        _import_libraries()
        from botocore.exceptions import BotoCoreError

        with suppress(BotoCoreError):
            aws_session().get_credentials()


async def send(choice: ModelChoice, request: Request, *, stream: bool) -> Reply:
    """Make one request, with no retries. Raises NoAnswer if it isn't answered.

    If it's cancelled when the whole answer has already arrived, it returns the
    answer, because that has been paid for.
    """
    if config.uses_fake():
        from hyperscale.ai import fakes

        return await fakes.send(request)
    client = await _client_for_one_call(request.timeout)
    over = threading.Event()

    def refuse_if_over(**kwargs: Any) -> None:
        """Signing can wait for new credentials until after the call is over."""
        if over.is_set():
            raise NoAnswer("cancelled")

    client.meta.events.register_first("before-send", refuse_if_over)
    try:
        response = await _converse(client, choice, request, stream=stream)
    finally:
        over.set()
        client.close()
    reply = _whole_reply(response)
    if reply is None:
        raise NoAnswer(
            "model_error",
            request_id=response.provider_response_id,
            error_code="incomplete",
        )
    return reply


async def _converse(
    client: BedrockRuntimeClient, choice: ModelChoice, request: Request, *, stream: bool
) -> ModelResponse:
    from pydantic_ai.direct import model_request
    from pydantic_ai.direct import model_request_stream
    from pydantic_ai.exceptions import ModelAPIError
    from pydantic_ai.exceptions import UserError
    from pydantic_ai.models.bedrock import BedrockConverseModel
    from pydantic_ai.providers.bedrock import BedrockProvider

    try:
        model: BedrockConverseModel = BedrockConverseModel(
            choice.model_id, provider=BedrockProvider(bedrock_client=client)
        )
    except UserError as error:  # It isn't on the Converse API.
        raise NoAnswer("model_error", error_code=UNSUPPORTED) from error
    messages = _messages(choice, request)
    settings = _settings(choice, request)
    parameters = _parameters(request)
    streamed = None
    # `instrument=False`, or an app's own tracing would record the content.
    try:
        if not stream:
            return await model_request(
                model,
                messages,
                model_settings=settings,
                model_request_parameters=parameters,
                instrument=False,
            )
        async with model_request_stream(
            model,
            messages,
            model_settings=settings,
            model_request_parameters=parameters,
            instrument=False,
        ) as streamed:
            async for _ in streamed:
                pass
    except (Exception, asyncio.CancelledError) as error:
        if streamed is None or _whole_reply(streamed.get()) is None:
            if isinstance(error, ModelAPIError):
                request_id = streamed and streamed.provider_response_id
                raise _no_answer(error, request_id) from error
            raise
    return streamed.get()


def _messages(choice: ModelChoice, request: Request) -> list[ModelMessage]:
    from pydantic_ai import messages

    content: list[messages.UserContent] = []
    for part in request.parts:
        match part:
            case str():
                content.append(part)
            case CachePoint():
                # One that comes first is in `_settings`.
                if choice.cache and content:
                    content.append(messages.CachePoint())
            case _:
                content.append(
                    messages.BinaryContent(data=part.data, media_type=part.media_type)
                )
    return [
        messages.ModelRequest(
            parts=[messages.UserPromptPart(content)],
            instructions=request.instructions if request.instructions.strip() else None,
        )
    ]


def _settings(choice: ModelChoice, request: Request) -> BedrockModelSettings:
    settings: BedrockModelSettings = {
        "max_tokens": request.max_tokens,
        # pydantic-ai ignores `timeout` on Bedrock.
        "request_timeout": request.timeout,
    }
    if effort := request.effort or choice.thinking:
        settings["thinking"] = effort
    if choice.cache and isinstance(request.parts[0], CachePoint):
        settings["bedrock_cache_instructions"] = True
    return settings


def _parameters(request: Request) -> ModelRequestParameters:
    from pydantic_ai.models import ModelRequestParameters
    from pydantic_ai.output import OutputObjectDefinition

    return ModelRequestParameters(
        output_mode="native",
        output_object=OutputObjectDefinition(json_schema=request.schema, strict=True),
    )


def _whole_reply(response: ModelResponse) -> Reply | None:
    """None if Bedrock hasn't said why it stopped and what it used."""
    stop = (response.provider_details or {}).get("finish_reason")
    usage = response.usage
    if not stop or not usage.input_tokens:
        return None
    return Reply(
        text=response.text or "",
        stop=stop,
        usage=Usage(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            cache_write_tokens=usage.cache_write_tokens,
        ),
        request_id=response.provider_response_id or "",
    )


def _no_answer(error: ModelAPIError, request_id: str | None) -> NoAnswer:
    from botocore.exceptions import ClientError
    from pydantic_ai.exceptions import ModelFeatureUnsupportedError
    from pydantic_ai.exceptions import ModelRequestTimeout
    from pydantic_ai.exceptions import ModelTimeoutError

    if isinstance(error, ModelFeatureUnsupportedError):
        return NoAnswer("model_error", error_code=UNSUPPORTED)
    timed_out = isinstance(error, ModelRequestTimeout | ModelTimeoutError)
    reason = "timeout" if timed_out else "model_error"
    cause = error.__cause__
    if not isinstance(cause, ClientError):
        return NoAnswer(
            reason, request_id=request_id, error_code=type(cause or error).__name__
        )
    details = cause.response.get("Error", {})
    metadata = cause.response.get("ResponseMetadata", {})
    return NoAnswer(
        reason,
        status=metadata.get("HTTPStatusCode"),
        request_id=metadata.get("RequestId") or request_id,
        error_code=details.get("Code"),
        aws_message=details.get("Message") or "",
    )


@cache
def aws_session() -> Session:
    import boto3.session

    return boto3.session.Session()


# Held to import, and to use the session, which isn't safe to share.
_making_a_client = threading.Lock()


def _replace_the_lock() -> None:
    """A thread that held it when this process was forked isn't here to let go."""
    global _making_a_client
    _making_a_client = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_replace_the_lock)


async def _client_for_one_call(timeout: float) -> BedrockRuntimeClient:
    """Make a client in a thread, which is left behind if this is cancelled.

    Imports and credentials can be slow, and neither can be interrupted. Work
    in asyncio's own threads would hold up `asyncio.run`, which waits for them.
    """
    from anyio import to_thread

    abandoned = threading.Event()
    made: list[BedrockRuntimeClient] = []

    def make() -> None:
        with _making_a_client:
            if abandoned.is_set():
                return
            made.append(runtime_client(timeout))
        if abandoned.is_set():
            made[0].close()

    try:
        await to_thread.run_sync(make, abandon_on_cancel=True)
    except asyncio.CancelledError:
        abandoned.set()
        # It may have been made just before that. Closing twice is harmless.
        for client in made:
            client.close()
        raise
    return made[0]


def runtime_client(timeout: float) -> BedrockRuntimeClient:
    """A client for one call, as a read timeout belongs to a client.

    It's cheap once the session is warm, and it opens a new connection. With no
    retries, an old one that AWS had dropped would fail the call.
    """
    _import_libraries()
    from botocore.config import Config

    _quieten_botocore()
    return aws_session().client(  # pyright: ignore[reportUnknownMemberType]
        "bedrock-runtime",
        region_name=config.REGION,
        config=Config(
            connect_timeout=CONNECT_TIMEOUT,
            read_timeout=timeout,
            retries={"total_max_attempts": 1},
        ),
    )


def _import_libraries() -> None:
    for name in (
        "boto3",
        "pydantic_ai.direct",
        "pydantic_ai.models.bedrock",
        "pydantic_ai.providers.bedrock",
    ):
        import_module(name)


def _quieten_botocore() -> None:
    """At DEBUG, botocore logs each request and answer in full."""
    names = [
        n
        for n in list(logging.root.manager.loggerDict)
        if n.partition(".")[0] == "botocore"
    ]
    # The parent first, as the others may take their level from it.
    for name in sorted(names):
        botocore_logger = logging.getLogger(name)
        if botocore_logger.getEffectiveLevel() < logging.INFO:
            botocore_logger.setLevel(logging.INFO)
