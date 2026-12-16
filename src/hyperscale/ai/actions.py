from dataclasses import dataclass
from importlib import import_module
from typing import Any
from typing import get_args
from typing import Literal

from django.conf import settings

from hyperscale.ai.errors import AIUnavailable

type ModelClass = Literal["economy", "balanced", "flagship"]
type BudgetTier = Literal["tiny", "small", "standard", "large"]
type Residency = Literal["global", "eu", "uk"]
type Effort = Literal["low", "medium", "high"]

MAX_TOKENS: dict[BudgetTier, int] = {
    "tiny": 1000,
    "small": 4000,
    "standard": 8000,
    "large": 32000,
}

MODEL_CLASSES: tuple[ModelClass, ...] = get_args(ModelClass.__value__)
EFFORTS: tuple[Effort, ...] = get_args(Effort.__value__)
# Widest first.
RESIDENCIES: tuple[Residency, ...] = ("global", "eu", "uk")

_KNOWN_VALUES: dict[str, tuple[str | None, ...]] = {
    "model_class": MODEL_CLASSES,
    "budget_tier": tuple(MAX_TOKENS),
    "residency": (None, *RESIDENCIES),
    "effort": (None, *EFFORTS),
}


@dataclass(frozen=True)
class Action:
    """One thing an app asks a model to do. Define it at module level.

    ``residency`` is where its data may be processed, when that is stricter
    than the app's own. ``effort`` overrides the central setting's.
    """

    name: str
    model_class: ModelClass
    budget_tier: BudgetTier
    residency: Residency | None = None
    effort: Effort | None = None

    def __post_init__(self) -> None:
        # Equal when its module is loaded twice. A different action with the
        # same name is kept too, for the system check to report.
        if self not in _registry:
            _registry.append(self)


_registry: list[Action] = []


def registered_actions() -> list[Action]:
    return list(_registry)


def load_actions() -> None:
    """Import the URLconf, as actions are defined beside the views that use them."""
    if urlconf := getattr(settings, "ROOT_URLCONF", None):
        import_module(urlconf)


def unknown_values(action: Action) -> dict[str, Any]:
    """The fields whose value isn't one we know, for apps that don't type-check."""
    return {
        field: getattr(action, field)
        for field, known in _KNOWN_VALUES.items()
        if getattr(action, field) not in known
    }


def is_wider(residency: Residency, than: Residency) -> bool:
    return RESIDENCIES.index(residency) < RESIDENCIES.index(than)


def app_residency(unset: Residency | None = None) -> Residency | None:
    """The app's residency: ``unset`` if it has none, None if we don't know it."""
    value = getattr(settings, "HYPERSCALE_AI_RESIDENCY", None) or unset
    return next((known for known in RESIDENCIES if known == value), None)


def effective_residency(action: Action, unset: Residency | None = None) -> Residency:
    """Where this action's data may be processed: its own residency, or the app's.

    ``unset`` is the app's residency if it has none.
    """
    if unknown_values(action):
        raise AIUnavailable("invalid_action")
    app = app_residency(unset)
    if app is None:
        raise AIUnavailable("no_model_setting")
    if action.residency is None:
        return app
    if is_wider(action.residency, than=app):
        raise AIUnavailable("residency_too_wide")
    return action.residency
