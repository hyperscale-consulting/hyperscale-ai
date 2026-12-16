from dataclasses import dataclass
from typing import Literal

from django.conf import settings

from hyperscale.ai.errors import AIUnavailable

type ModelClass = Literal["economy", "balanced", "flagship"]
type BudgetTier = Literal["tiny", "small", "standard", "large"]
type Residency = Literal["global", "eu", "uk"]

MAX_TOKENS: dict[BudgetTier, int] = {
    "tiny": 1000,
    "small": 4000,
    "standard": 8000,
    "large": 32000,
}

# Widest first.
RESIDENCIES: tuple[Residency, ...] = ("global", "eu", "uk")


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
    effort: Literal["low", "medium", "high"] | None = None

    def __post_init__(self) -> None:
        # Equal when its module is loaded twice. A different action with the
        # same name is kept too, for the system check to report.
        if self not in _registry:
            _registry.append(self)


_registry: list[Action] = []


def registered_actions() -> list[Action]:
    return list(_registry)


def is_wider(residency: Residency, than: Residency) -> bool:
    return RESIDENCIES.index(residency) < RESIDENCIES.index(than)


def app_residency() -> Residency | None:
    """The app's residency, or None if it is unset or not one we know."""
    value = getattr(settings, "HYPERSCALE_AI_RESIDENCY", None)
    return next((known for known in RESIDENCIES if known == value), None)


def effective_residency(action: Action) -> Residency:
    """Where this action's data may be processed: its own residency, or the app's."""
    app = app_residency()
    if app is None:
        raise AIUnavailable("no_model_setting")
    if action.residency is None:
        return app
    if is_wider(action.residency, than=app):
        raise AIUnavailable("residency_too_wide")
    return action.residency
