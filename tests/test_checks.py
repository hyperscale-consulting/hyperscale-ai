import sys
from pathlib import Path
from typing import Any

import pytest
from django.core.checks import CheckMessage
from django.core.checks import run_checks
from pytest_django.fixtures import Settings

from hyperscale.ai import Action
from hyperscale.ai.actions import BudgetTier
from hyperscale.ai.actions import Residency

CONFIGURED = {
    "HYPERSCALE_AI_PARAMETER": "/example/ai/test",
    "HYPERSCALE_AI_RESIDENCY": "eu",
    "CREDIT_SERVICE_BASE_URL": "https://credits.example",
    "CREDIT_SERVICE_API_KEY": "canary-key",
}


@pytest.fixture(autouse=True)
def configured(settings: Settings) -> None:
    for name, value in CONFIGURED.items():
        setattr(settings, name, value)


def our_errors() -> list[CheckMessage]:
    """Through Django's own registry, as `manage.py check` runs them."""
    found = [m for m in run_checks() if str(m.id).startswith("hyperscale_ai.")]
    assert all(m.is_serious() for m in found)
    return found


def ids() -> list[str | None]:
    return [error.id for error in our_errors()]


def action(
    name: str = "draft",
    budget_tier: BudgetTier = "small",
    residency: Residency | None = None,
) -> Action:
    return Action(
        name, model_class="balanced", budget_tier=budget_tier, residency=residency
    )


def test_quiet_when_all_is_well() -> None:
    action("first")
    action("second", residency="eu")
    action("third", residency="uk")

    assert ids() == []


def test_an_action_wider_than_its_app() -> None:
    action("fine", residency="uk")
    action("too_wide", residency="global")

    [error] = our_errors()

    assert error.id == "hyperscale_ai.E001"
    assert "'too_wide'" in error.msg


def test_two_different_actions_with_one_name() -> None:
    action("draft")
    action("draft", budget_tier="large")
    action("draft", budget_tier="tiny")
    action("other")

    [error] = our_errors()

    assert error.id == "hyperscale_ai.E002"
    assert "'draft'" in error.msg


def test_the_same_action_defined_again_is_fine() -> None:
    action("draft")
    action("draft")

    assert ids() == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_class", "ballanced"),
        ("budget_tier", "huge"),
        ("residency", "UK"),
        ("effort", "max"),
    ],
)
def test_an_action_with_an_unknown_value(field: str, value: str) -> None:
    fields: dict[str, Any] = {"model_class": "balanced", "budget_tier": "small"}
    fields[field] = value
    Action("misspelt", **fields)

    [error] = our_errors()

    assert error.id == "hyperscale_ai.E005"
    assert "'misspelt'" in error.msg
    assert field in error.msg and repr(value) in error.msg


def test_each_unknown_value_is_reported() -> None:
    fields: dict[str, Any] = {"model_class": "x", "budget_tier": "y"}
    Action("misspelt", **fields)

    assert ids() == ["hyperscale_ai.E005"] * 2


@pytest.mark.parametrize("name", CONFIGURED)
def test_each_setting_is_needed_outside_debug(settings: Settings, name: str) -> None:
    setattr(settings, name, "")

    [error] = our_errors()

    assert error.id == "hyperscale_ai.E003"
    assert error.hint is not None
    assert [n for n in CONFIGURED if n in error.hint] == [name]
    assert "canary-key" not in str(error)


def test_every_missing_setting_is_named_at_once(settings: Settings) -> None:
    for name in CONFIGURED:
        delattr(settings, name)

    [error] = our_errors()

    assert error.id == "hyperscale_ai.E003"
    assert error.hint is not None
    assert all(name in error.hint for name in CONFIGURED)


def test_quiet_in_debug_with_nothing_set(settings: Settings) -> None:
    settings.DEBUG = True
    for name in CONFIGURED:
        delattr(settings, name)
    action("draft", residency="global")

    assert ids() == []


@pytest.mark.parametrize("debug", [True, False])
def test_an_unknown_residency(settings: Settings, debug: bool) -> None:
    settings.DEBUG = debug
    settings.HYPERSCALE_AI_RESIDENCY = "us"
    action("draft", residency="global")

    [error] = our_errors()

    assert error.id == "hyperscale_ai.E004"
    assert "'us'" in error.msg


def test_actions_beside_views_are_checked(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "lazy_views.py").write_text(
        "from hyperscale.ai import Action\n"
        "DRAFT = Action('beside_a_view', model_class='balanced',\n"
        "               budget_tier='small', residency='global')\n"
    )
    (tmp_path / "lazy_urls.py").write_text("import lazy_views\nurlpatterns = []\n")
    monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])
    settings.ROOT_URLCONF = "lazy_urls"

    [error] = our_errors()

    assert error.id == "hyperscale_ai.E001"
    assert "'beside_a_view'" in error.msg
