"""The development fake, which answers in place of `bedrock.send`.

`config.uses_fake` says when. `credits.py` fakes the credit service then too.
The `ai_fake` pytest fixture shares what isn't about the app's own function.
"""

import json
import logging
from collections.abc import Iterator
from typing import Any
from typing import cast

from django.conf import settings
from django.utils.module_loading import import_string

from hyperscale.ai.bedrock import NoAnswer
from hyperscale.ai.bedrock import Reply
from hyperscale.ai.bedrock import Request
from hyperscale.ai.bedrock import Usage
from hyperscale.ai.errors import AIUnavailable

logger = logging.getLogger(__name__)


async def send(request: Request) -> Reply:
    """Answer from the app's own function, named in `HYPERSCALE_AI_FAKE`."""
    from anyio import to_thread

    call = request.call
    assert call
    path = settings.HYPERSCALE_AI_FAKE
    try:
        # In a thread, so it may use the ORM.
        answer: object = await to_thread.run_sync(
            import_string(path), call.action, call.prompt, abandon_on_cancel=True
        )
        if isinstance(answer, dict):
            return whole_reply(cast("dict[str, Any]", answer))
        problem = f"returned {type(answer).__name__}, not a dict"
    except AIUnavailable as error:
        raise NoAnswer(error.reason) from None
    except Exception as error:
        # Its message may hold content.
        problem = f"raised {type(error).__name__}"
    # All in the message, as that is all a console shows by default.
    logger.error("ai.fake_failed: %s %s", path, problem)
    raise NoAnswer("model_error", error_code="fake_failed")


def whole_reply(answer: dict[str, Any]) -> Reply:
    return Reply(json.dumps(answer), "end_turn", Usage(0, 0, 0, 0), "fake")


def check_schema(schema: dict[str, Any]) -> None:
    """Raise ValueError for an object that Bedrock would be sent left open.

    Bedrock wants `additionalProperties: false` on every object. pydantic-ai adds
    it, but only where `type` is exactly "object", and it doesn't look inside an
    object or an array whose `type` is missing or a list.
    """
    _check_node(schema, "#", reached=True)


def _check_node(node: object, path: str, *, reached: bool) -> None:
    """``reached`` is whether pydantic-ai gets as far as this part."""
    if not isinstance(node, dict):
        return
    schema = cast("dict[str, Any]", node)
    kind = schema.get("type")
    kinds = cast("list[Any]", kind) if isinstance(kind, list) else [kind]
    is_object = "object" in kinds or (kind is None and "properties" in schema)
    closed = schema.get("additionalProperties") is False
    if is_object and not closed and not (reached and kind == "object"):
        raise ValueError(
            f"The object at {path} in the output schema needs "
            '"additionalProperties": false. It is added for you only where "type" is '
            '"object", and not inside anything whose "type" is missing or a list.'
        )
    for keyword, child_reached in {
        "properties": reached and kind == "object",
        "patternProperties": reached and kind == "object",
        "items": reached and kind == "array",
        "prefixItems": reached and kind == "array",
        "anyOf": reached,
        "allOf": reached,
        "oneOf": reached,
        "$defs": reached and path == "#",
    }.items():
        where = f"{path}/{keyword}"
        for child_path, child in _children(keyword, schema.get(keyword), where):
            _check_node(child, child_path, reached=child_reached)


def _children(keyword: str, value: object, path: str) -> Iterator[tuple[str, object]]:
    """The schemas under a keyword, each with its JSON pointer."""
    if isinstance(value, list):
        for index, child in enumerate(cast("list[object]", value)):
            yield f"{path}/{index}", child
    elif keyword == "items":
        yield path, value
    elif isinstance(value, dict):
        for name, child in cast("dict[str, object]", value).items():
            yield f"{path}/{name.replace('~', '~0').replace('/', '~1')}", child
