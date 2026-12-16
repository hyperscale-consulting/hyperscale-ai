"""Send each action's sample request to its real model.

It reserves no credits. It prints codes, and never what was sent or answered.
"""

import asyncio
from collections.abc import Callable
from importlib import import_module
from typing import Any

from django.conf import settings
from django.core.management.base import BaseCommand
from django.core.management.base import CommandError
from django.core.management.base import CommandParser

from hyperscale.ai import bedrock
from hyperscale.ai import calls
from hyperscale.ai import config
from hyperscale.ai.actions import Action
from hyperscale.ai.actions import load_actions
from hyperscale.ai.actions import registered_actions
from hyperscale.ai.bedrock import NoAnswer
from hyperscale.ai.calls import MAX_TIMEOUT
from hyperscale.ai.calls import Metadata
from hyperscale.ai.calls import Output
from hyperscale.ai.calls import Prompt
from hyperscale.ai.errors import AIError

type Probes = dict[str, Callable[[], dict[str, Any]]]


class Command(BaseCommand):
    help = (
        "Send each AI action's sample request to its real model, and say which "
        "work. The requests cost money, but use no credits."
    )

    def add_arguments(self, parser: CommandParser) -> None:
        parser.add_argument("--action", metavar="NAME", help="Try only this action.")
        parser.add_argument(
            "--stream", action="store_true", help="Stream the answers, as arun does."
        )
        parser.add_argument(
            "--timeout",
            type=float,
            metavar="SECONDS",
            help="Use this timeout instead of each probe's own.",
        )

    def handle(self, *args: Any, **options: Any) -> None:
        if config.uses_fake():
            raise CommandError(
                "HYPERSCALE_AI_FAKE is in use, so this would test no model. Set "
                "HYPERSCALE_AI_PARAMETER or HYPERSCALE_AI_CONFIG_FILE."
            )
        timeout = options["timeout"]
        if timeout is not None and not 0 < timeout <= MAX_TIMEOUT:
            raise CommandError(
                f"--timeout must be above 0 and at most {MAX_TIMEOUT} seconds."
            )
        probes = _load_probes()
        load_actions()
        actions = {action.name: action for action in registered_actions()}
        names = _names_to_try(options["action"], actions, probes)

        # Or the first call would load it all, out of its own timeout.
        bedrock.warm()
        failed = 0
        for name in names:
            if name not in probes:
                line = f"NO PROBE {name}"
            elif name not in actions:
                line = f"FAIL {name} unknown_action"
            else:
                line = _try(actions[name], probes[name], options["stream"], timeout)
            failed += not line.startswith("OK ")
            self.stdout.write(line)
        if failed:
            raise CommandError(f"{failed} of {len(names)} AI actions failed.")


def _load_probes() -> Probes:
    name = getattr(settings, "HYPERSCALE_AI_PROBES", "")
    if not name:
        raise CommandError(
            "Set HYPERSCALE_AI_PROBES to the module that holds the app's PROBES."
        )
    return import_module(name).PROBES


def _names_to_try(
    only: str | None, actions: dict[str, Action], probes: Probes
) -> list[str]:
    if only is not None:
        if only not in actions:
            raise CommandError(f"No AI action is named {only!r}.")
        return [only]
    if not actions:
        raise CommandError("This app has no AI actions.")
    return list(dict.fromkeys([*actions, *probes]))


def _try(
    action: Action,
    probe: Callable[[], dict[str, Any]],
    stream: bool,
    timeout: float | None,
) -> str:
    try:
        request = dict(probe())
        if timeout is not None:
            request["timeout"] = timeout
        _ask(action, stream, **request)
    except Exception as error:
        return f"FAIL {action.name} {_code(error)}"
    return f"OK {action.name}"


def _ask(
    action: Action,
    stream: bool,
    *,
    instructions: str,
    prompt: Prompt,
    output: Output,
    parse: Callable[[Any], Any] | None = None,
    metadata: Metadata | None = None,
    timeout: float = 30,
) -> None:
    """What `run` does, without the credits."""
    choice = config.choose_model(action)
    request = calls.build_request(
        action,
        instructions=instructions,
        prompt=prompt,
        output=output,
        timeout=timeout,
        metadata=metadata,
    )
    reply = asyncio.run(calls.ask(choice, request, stream=stream))
    if isinstance(reply, NoAnswer):
        raise reply
    calls.read(reply, output, parse)


def _code(error: Exception) -> str:
    """Never the error's message, which can hold content."""
    if isinstance(error, NoAnswer):
        timed_out = error.reason == "timeout"
        return error.reason if timed_out else error.error_code or error.reason
    return error.reason if isinstance(error, AIError) else type(error).__name__
