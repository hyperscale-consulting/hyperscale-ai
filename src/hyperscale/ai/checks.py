from importlib import import_module
from typing import Any

from django.conf import settings
from django.core.checks import CheckMessage
from django.core.checks import Error

from hyperscale.ai.actions import app_residency
from hyperscale.ai.actions import is_wider
from hyperscale.ai.actions import registered_actions
from hyperscale.ai.actions import RESIDENCIES
from hyperscale.ai.actions import unknown_values

REQUIRED_SETTINGS = (
    "HYPERSCALE_AI_PARAMETER",
    "HYPERSCALE_AI_RESIDENCY",
    "CREDIT_SERVICE_BASE_URL",
    "CREDIT_SERVICE_API_KEY",
)


def check_actions(app_configs: object, **kwargs: Any) -> list[CheckMessage]:
    """E001: no action wider than its app. E002: one action to a name.

    E005: no action with a value we don't know.
    """
    # Actions are defined beside the views that use them, so load those first.
    if urlconf := getattr(settings, "ROOT_URLCONF", None):
        import_module(urlconf)
    actions = registered_actions()
    app = app_residency()
    errors: list[CheckMessage] = []
    for action in actions:
        unknown = unknown_values(action)
        for field, value in unknown.items():
            errors.append(
                Error(
                    f"AI action {action.name!r} has an unknown {field}, {value!r}.",
                    id="hyperscale_ai.E005",
                )
            )
        if "residency" in unknown or app is None or action.residency is None:
            continue
        if is_wider(action.residency, than=app):
            errors.append(
                Error(
                    f"AI action {action.name!r} has residency {action.residency!r}, "
                    f"which is wider than the app's, {app!r}.",
                    hint="Remove the action's residency, or make it stricter.",
                    id="hyperscale_ai.E001",
                )
            )
    names = [action.name for action in actions]
    for name in dict.fromkeys(names):
        if names.count(name) > 1:
            errors.append(
                Error(
                    f"Different AI actions are named {name!r}.",
                    hint="Give each action its own name.",
                    id="hyperscale_ai.E002",
                )
            )
    return errors


def check_settings(app_configs: object, **kwargs: Any) -> list[CheckMessage]:
    """E003: nothing missing outside DEBUG. E004: a residency we know."""
    errors: list[CheckMessage] = []
    missing = [name for name in REQUIRED_SETTINGS if not getattr(settings, name, "")]
    if missing and not settings.DEBUG:
        errors.append(
            Error(
                "Settings that AI calls need are empty.",
                hint=f"Set {', '.join(missing)}.",
                id="hyperscale_ai.E003",
            )
        )
    residency = getattr(settings, "HYPERSCALE_AI_RESIDENCY", "")
    if residency and app_residency() is None:
        errors.append(
            Error(
                f"HYPERSCALE_AI_RESIDENCY is {residency!r}.",
                hint=f"Set it to one of {', '.join(RESIDENCIES)}.",
                id="hyperscale_ai.E004",
            )
        )
    return errors
