import subprocess
import sys
from typing import Any

import pytest
from pytest_django.fixtures import Settings

from hyperscale.ai import Action
from hyperscale.ai import AIError
from hyperscale.ai import AIUnavailable
from hyperscale.ai import InsufficientCredits
from hyperscale.ai import UnusableAnswer
from hyperscale.ai.actions import effective_residency
from hyperscale.ai.actions import MAX_TOKENS
from hyperscale.ai.actions import registered_actions
from hyperscale.ai.actions import Residency


def action(name: str = "draft", residency: Residency | None = None) -> Action:
    return Action(
        name, model_class="balanced", budget_tier="small", residency=residency
    )


def test_an_action_registers_itself() -> None:
    first, second = action("first"), action("second")

    assert registered_actions() == [first, second]


def test_the_same_action_defined_again_is_registered_once() -> None:
    again = [action("draft"), action("draft")]

    assert registered_actions() == again[:1]


def test_different_actions_with_one_name_are_both_registered() -> None:
    both = [action("draft"), action("draft", "uk")]

    assert registered_actions() == both


def test_max_tokens_by_budget_tier() -> None:
    assert MAX_TOKENS == {
        "tiny": 1000,
        "small": 4000,
        "standard": 8000,
        "large": 32000,
    }


@pytest.mark.parametrize(
    "app,own,expected",
    [
        ("global", None, "global"),
        ("eu", None, "eu"),
        ("uk", None, "uk"),
        ("global", "global", "global"),
        ("global", "eu", "eu"),
        ("global", "uk", "uk"),
        ("eu", "eu", "eu"),
        ("eu", "uk", "uk"),
        ("uk", "uk", "uk"),
    ],
)
def test_residency_is_the_actions_own_else_the_apps(
    settings: Settings, app: str, own: Residency | None, expected: str
) -> None:
    settings.HYPERSCALE_AI_RESIDENCY = app

    assert effective_residency(action(residency=own)) == expected


@pytest.mark.parametrize("app,own", [("eu", "global"), ("uk", "global"), ("uk", "eu")])
def test_an_action_wider_than_its_app_is_refused(
    settings: Settings, app: str, own: Residency
) -> None:
    settings.HYPERSCALE_AI_RESIDENCY = app

    with pytest.raises(AIUnavailable) as refused:
        effective_residency(action(residency=own))

    assert refused.value.reason == "residency_too_wide"


@pytest.mark.parametrize("app", ["", "us", "EU", None])
@pytest.mark.parametrize("own", [None, "uk"])
def test_an_app_with_no_valid_residency_is_refused(
    settings: Settings, app: str | None, own: Residency | None
) -> None:
    settings.HYPERSCALE_AI_RESIDENCY = app

    with pytest.raises(AIUnavailable) as refused:
        effective_residency(action(residency=own))

    assert refused.value.reason == "no_model_setting"


@pytest.mark.parametrize(
    "fields",
    [
        {"model_class": "ballanced"},
        {"budget_tier": "huge"},
        {"residency": "UK"},
        {"effort": "max"},
    ],
)
def test_an_invalid_action_registers_but_cannot_be_used(
    settings: Settings, fields: dict[str, Any]
) -> None:
    settings.HYPERSCALE_AI_RESIDENCY = "global"
    good: dict[str, Any] = {"model_class": "balanced", "budget_tier": "small"}

    invalid = Action("draft", **good | fields)

    assert registered_actions() == [invalid]
    with pytest.raises(AIUnavailable) as refused:
        effective_residency(invalid)
    assert refused.value.reason == "invalid_action"


@pytest.mark.parametrize(
    "error,consumed",
    [(InsufficientCredits, False), (AIUnavailable, False), (UnusableAnswer, True)],
)
def test_errors_say_whether_credits_were_used(
    error: type[AIError], consumed: bool
) -> None:
    raised = error("a_code")

    assert isinstance(raised, AIError)
    assert (raised.reason, str(raised)) == ("a_code", "a_code")
    assert raised.consumed is consumed


def test_importing_the_library_loads_neither_boto3_nor_pydantic_ai() -> None:
    code = (
        "import sys, hyperscale.ai, hyperscale.ai.config, hyperscale.ai.checks\n"
        "print([m for m in ('boto3', 'botocore', 'pydantic_ai') if m in sys.modules])"
    )

    loaded = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert loaded.stdout.strip() == "[]"
