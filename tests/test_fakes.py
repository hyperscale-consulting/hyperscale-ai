import asyncio
import logging
import subprocess
import sys
import uuid
from collections.abc import Sequence
from typing import Any

import pytest
from pydantic import BaseModel
from pytest_django.fixtures import Settings

from hyperscale.ai import Action
from hyperscale.ai import AIError
from hyperscale.ai import AIUnavailable
from hyperscale.ai import arun
from hyperscale.ai import Document
from hyperscale.ai import Image
from hyperscale.ai import run
from hyperscale.ai import UnusableAnswer
from hyperscale.ai import warm
from hyperscale.ai.config import SettingCache
from hyperscale.ai.config import uses_fake
from hyperscale.ai.content import Part
from tests.stubs import action
from tests.stubs import BAD_METADATA
from tests.stubs import FakeAWS
from tests.stubs import FakeCredits

SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
CANARY = "canary-content"
both = pytest.mark.parametrize("how", ["run", "arun"])

asked: list[tuple[Action, Sequence[Part]]] = []


def answer(action: Action, prompt: Sequence[Part]) -> dict[str, Any]:
    asked.append((action, prompt))
    return {"ok": True}


def down(action: Action, prompt: Sequence[Part]) -> dict[str, Any]:
    raise AIUnavailable("timeout")


def broken(action: Action, prompt: Sequence[Part]) -> dict[str, Any]:
    raise KeyError(CANARY)


def a_list(action: Action, prompt: Sequence[Part]) -> Any:
    return [CANARY]


def not_json(action: Action, prompt: Sequence[Part]) -> Any:
    return {CANARY: object()}


@pytest.fixture(autouse=True)
def nothing_real(
    aws: FakeAWS, credit_service: FakeCredits, monkeypatch: pytest.MonkeyPatch
) -> Any:
    """No test here may reach Bedrock, SSM or the credit service."""

    def ssm_client() -> Any:
        raise AssertionError("read the setting from AWS")

    monkeypatch.setattr("hyperscale.ai.config.ssm_client", ssm_client)
    asked.clear()
    yield
    assert (aws.requests, credit_service.calls) == ([], [])


@pytest.fixture(autouse=True)
def fake_in_use(settings: Settings) -> None:
    settings.DEBUG = True
    settings.HYPERSCALE_AI_FAKE = "tests.test_fakes.answer"


def call(how: str, given: Action | None = None, **options: Any) -> Any:
    known: dict[str, Any] = {"instructions": "", "prompt": "hello", "output": SCHEMA}
    if how == "run":
        return run(given or action(), **known | options)
    return asyncio.run(arun(given or action(), **known | options))


def reason(how: str, given: Action | None = None, **options: Any) -> str:
    with pytest.raises(AIUnavailable) as caught:
        call(how, given, **options)
    return caught.value.reason


@both
def test_the_fake_answers_with_nothing_else_set(how: str) -> None:
    photo = Image(b"photo", "image/jpeg")

    assert call(how, prompt=["hello", photo]) == {"ok": True}

    assert asked == [(action(), ("hello", photo))]


@both
def test_the_answer_is_read_as_a_real_one_is(how: str) -> None:
    class Answer(BaseModel):
        ok: bool

    class Other(BaseModel):
        missing: str

    assert call(how, output=Answer) == Answer(ok=True)
    with pytest.raises(UnusableAnswer):
        call(how, output=Other)


@both
def test_fake_is_never_used_outside_debug(settings: Settings, how: str) -> None:
    settings.DEBUG = False
    settings.HYPERSCALE_AI_RESIDENCY = "global"

    assert reason(how) == "no_model_setting"
    assert asked == []


@both
def test_nothing_set_in_debug_is_unavailable(settings: Settings, how: str) -> None:
    del settings.HYPERSCALE_AI_FAKE

    assert reason(how) == "no_model_setting"


@both
@pytest.mark.parametrize(
    "name", ["HYPERSCALE_AI_PARAMETER", "HYPERSCALE_AI_CONFIG_FILE"]
)
def test_a_configured_setting_beats_the_fake(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, how: str, name: str
) -> None:
    monkeypatch.setattr("hyperscale.ai.config.central_setting", SettingCache())
    settings.HYPERSCALE_AI_RESIDENCY = "global"
    setattr(settings, name, "/nowhere")

    assert not uses_fake()
    assert reason(how) == "no_model_setting"
    assert asked == []


@both
@pytest.mark.parametrize(
    "residency,fields,expected",
    [
        ("us", {}, "no_model_setting"),
        ("", {"budget_tier": "huge"}, "invalid_action"),
        ("uk", {"residency": "eu"}, "residency_too_wide"),
    ],
)
def test_a_bad_action_or_residency_still_fails(
    settings: Settings, how: str, residency: str, fields: dict[str, Any], expected: str
) -> None:
    settings.HYPERSCALE_AI_RESIDENCY = residency

    assert reason(how, action(**fields)) == expected
    assert asked == []


@pytest.mark.parametrize(
    "app,own,model",
    [
        (None, None, "global.anthropic.fake-balanced"),
        (None, "uk", "anthropic.fake-balanced"),
        ("eu", None, "eu.anthropic.fake-balanced"),
    ],
)
def test_the_model_cannot_be_mistaken_for_a_real_one(
    settings: Settings,
    caplog: pytest.LogCaptureFixture,
    app: str | None,
    own: str | None,
    model: str,
) -> None:
    caplog.set_level(logging.INFO)
    settings.HYPERSCALE_AI_RESIDENCY = app

    call("run", action(residency=own))

    [record] = caplog.records
    assert (record.message, vars(record)["model"]) == ("ai.call_settled", model)


TOO_BIG = Image(bytes(3_750_001), "image/png")


@both
@pytest.mark.parametrize(
    "prompt",
    [
        " ",
        [TOO_BIG],
        [Image(b"", "image/tiff")],
        [Image(b"", "image/png")] * 21,
        [Document(b"", "application/pdf")],
        [Document(b"", "application/pdf")] * 6 + ["read"],
    ],
    ids=["blank", "too big", "type", "too many", "no text", "too many PDFs"],
)
def test_fake_refuses_what_bedrock_refuses(how: str, prompt: Any) -> None:
    with pytest.raises(ValueError):
        call(how, prompt=prompt)

    assert asked == []


@both
def test_metadata_is_checked(how: str) -> None:
    assert call(how, metadata={"user_id": uuid.uuid4()}) == {"ok": True}
    asked.clear()

    for metadata in BAD_METADATA:
        with pytest.raises(ValueError, match="'object_id'"):
            call(how, metadata=metadata)

    assert asked == []


@both
def test_the_fake_may_be_unavailable(settings: Settings, how: str) -> None:
    settings.HYPERSCALE_AI_FAKE = "tests.test_fakes.down"

    assert reason(how) == "timeout"


@both
@pytest.mark.parametrize(
    "name,said",
    [
        ("broken", "raised KeyError"),
        ("a_list", "returned list, not a dict"),
        ("not_json", "raised TypeError"),
        ("missing", "raised ImportError"),
    ],
)
def test_a_fake_that_does_not_work_says_so(
    settings: Settings,
    caplog: pytest.LogCaptureFixture,
    how: str,
    name: str,
    said: str,
) -> None:
    settings.HYPERSCALE_AI_FAKE = f"tests.test_fakes.{name}"

    with pytest.raises(AIError):
        call(how)

    [message] = [r.message for r in caplog.records if r.levelname == "ERROR"]
    assert message == f"ai.fake_failed: tests.test_fakes.{name} {said}"
    assert "canary" not in caplog.text


def test_warm_does_nothing(aws: FakeAWS) -> None:
    def get_credentials() -> Any:
        raise AssertionError("looked for credentials")

    aws.session.get_credentials = get_credentials

    warm()


def test_nothing_heavy_is_imported() -> None:
    code = (
        "import sys, django; from django.conf import settings\n"
        "settings.configure(DEBUG=True, HYPERSCALE_AI_FAKE='json.JSONDecoder')\n"
        "import hyperscale.ai as ai\n"
        "ai.warm()\n"
        "try: ai.run(ai.Action('a', 'balanced', 'tiny'), instructions='',"
        " prompt='a', output={})\n"
        "except ai.AIUnavailable: pass\n"
        "print([m for m in ('boto3', 'pydantic_ai') if m in sys.modules])"
    )

    ran = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert ran.stdout == "[]\n"
