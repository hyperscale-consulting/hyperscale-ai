"""The development fake, which answers in place of `bedrock.send`.

`config.uses_fake` says when. `credits.py` fakes the credit service then too.
"""

import json
import logging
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
