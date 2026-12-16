"""One request to Bedrock. Knows nothing about credits.

boto3 and pydantic-ai are slow to import, so they load on first use.
"""

import asyncio
import logging
import os
import threading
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

# pydantic-ai reads these when it loads.
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")

CONNECT_TIMEOUT = 3


@dataclass(frozen=True)
class Request:
    instructions: str = field(repr=False)
    parts: tuple[Part, ...] = field(repr=False)
    schema: dict[str, Any] = field(repr=False)
    max_tokens: int
    timeout: float
    effort: Effort | None = None  # beats the central setting's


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
    """Import boto3 and pydantic-ai now.

    Otherwise the first call does, and that takes a second or more of its timeout.
    """
    for name in (
        "boto3",
        "pydantic_ai.direct",
        "pydantic_ai.models.bedrock",
        "pydantic_ai.providers.bedrock",
    ):
        import_module(name)


async def send(choice: ModelChoice, request: Request, *, stream: bool) -> Reply:
    """Make one request, with no retries. Raises NoAnswer if it isn't answered.

    If it's cancelled when the whole answer has already arrived, it returns the
    answer, because that has been paid for.
    """
    # Loading modules, files and credentials would block the event loop.
    client = await asyncio.to_thread(runtime_client, request.timeout)
    try:
        response = await _converse(client, choice, request, stream=stream)
    finally:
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
    from pydantic_ai.models.bedrock import BedrockConverseModel
    from pydantic_ai.providers.bedrock import BedrockProvider

    model: BedrockConverseModel = BedrockConverseModel(
        choice.model_id, provider=BedrockProvider(bedrock_client=client)
    )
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
    from pydantic_ai.exceptions import ModelRequestTimeout
    from pydantic_ai.exceptions import ModelTimeoutError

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


_making_a_client = threading.Lock()


def runtime_client(timeout: float) -> BedrockRuntimeClient:
    """A client for one call, as a read timeout belongs to a client.

    It's cheap once the session is warm, and it opens a new connection. With no
    retries, an old one that AWS had dropped would fail the call.
    """
    warm()
    from botocore.config import Config

    # At DEBUG, botocore logs each request and answer in full.
    botocore_logger = logging.getLogger("botocore")
    if botocore_logger.level < logging.INFO:
        botocore_logger.setLevel(logging.INFO)
    # A session isn't safe to share between threads.
    with _making_a_client:
        return aws_session().client(  # pyright: ignore[reportUnknownMemberType]
            "bedrock-runtime",
            region_name=config.REGION,
            config=Config(
                connect_timeout=CONNECT_TIMEOUT,
                read_timeout=timeout,
                retries={"total_max_attempts": 1},
            ),
        )
