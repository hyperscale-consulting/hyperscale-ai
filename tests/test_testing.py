import asyncio
import os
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
from hyperscale.ai import Image
from hyperscale.ai import InsufficientCredits
from hyperscale.ai import run
from hyperscale.ai import UnusableAnswer
from hyperscale.ai.config import SettingCache
from hyperscale.ai.config import ssm_client
from hyperscale.ai.content import Part
from hyperscale.ai.testing import AIFake
from hyperscale.ai.testing import FakeReservation
from tests.stubs import action
from tests.stubs import BAD_METADATA
from tests.stubs import FakeAWS
from tests.stubs import FakeCredits

pytest_plugins = ["pytester"]

SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
KEY = "bedrock:global.anthropic.fake-balanced"
both = pytest.mark.parametrize("how", ["run", "arun"])


@pytest.fixture(autouse=True)
def nothing_real(aws: FakeAWS, credit_service: FakeCredits) -> Any:
    yield
    assert (aws.requests, credit_service.calls) == ([], [])


def call(how: str, given: Action | None = None, **options: Any) -> Any:
    known: dict[str, Any] = {"instructions": "", "prompt": "hello", "output": SCHEMA}
    if how == "run":
        return run(given or action(), **known | options)
    return asyncio.run(arun(given or action(), **known | options))


def failure[E: BaseException](kind: type[E], how: str, **options: Any) -> E:
    with pytest.raises(kind) as caught:
        call(how, **options)
    return caught.value


@both
@pytest.mark.parametrize("debug", [True, False])
def test_records_the_call_and_its_reservation(
    ai_fake: AIFake, settings: Settings, how: str, debug: bool
) -> None:
    settings.DEBUG = debug
    ai_fake.answer = {"ok": True}
    photo = Image(b"photo", "image/jpeg")

    result = call(
        how, instructions="Be brief.", prompt=["hi", photo], metadata={"user_id": 1}
    )

    assert result == {"ok": True}
    [made] = ai_fake.calls
    assert (made.action, made.instructions) == (action(), "Be brief.")
    assert (made.prompt, made.output) == (("hi", photo), SCHEMA)
    assert made.metadata == {"user_id": 1}
    assert ai_fake.reservations == [FakeReservation(KEY, "small", "settled")]


@both
def test_the_answer_may_depend_on_the_call(ai_fake: AIFake, how: str) -> None:
    def answer(action: Action, prompt: Sequence[Part]) -> dict[str, Any]:
        if prompt[0] == "down":
            raise AIUnavailable("timeout")
        if prompt[0] == "odd":
            raise UnusableAnswer("cut_off")
        return {"name": action.name, "asked": prompt[0]}

    ai_fake.answer = answer

    assert call(how) == {"name": "draft", "asked": "hello"}
    assert failure(AIUnavailable, how, prompt="down").reason == "timeout"
    assert failure(UnusableAnswer, how, prompt="odd").reason == "cut_off"
    outcomes = [reservation.outcome for reservation in ai_fake.reservations]
    assert outcomes == ["settled", "cancelled", "settled"]


@both
def test_the_answer_is_read_as_a_real_one_is(ai_fake: AIFake, how: str) -> None:
    class Answer(BaseModel):
        ok: bool

    def refuse(answer: Answer) -> None:
        raise UnusableAnswer("not_wanted")

    ai_fake.answer = {"ok": True}
    assert call(how, output=Answer) == Answer(ok=True)
    assert failure(UnusableAnswer, how, output=Answer, parse=refuse).reason == (
        "not_wanted"
    )

    ai_fake.answer = {"ok": "perhaps"}
    assert failure(UnusableAnswer, how, output=Answer).reason == "invalid_output"


@both
@pytest.mark.parametrize(
    "error,outcomes",
    [
        (InsufficientCredits("insufficient_credits"), []),
        (AIUnavailable("timeout"), ["cancelled"]),
        (UnusableAnswer("refused"), ["settled"]),
        (UnusableAnswer("a_reason_of_my_own"), ["settled"]),
    ],
    ids=["credits", "unavailable", "unusable", "own reason"],
)
def test_ai_fake_plays_each_failure(
    ai_fake: AIFake, how: str, error: AIError, outcomes: list[str]
) -> None:
    ai_fake.fail_with = error

    raised = failure(AIError, how)

    assert (type(raised), raised.reason) == (type(error), error.reason)
    assert [r.outcome for r in ai_fake.reservations] == outcomes
    assert len(ai_fake.calls) == len(outcomes)


@both
def test_failures_can_be_turned_off_again(ai_fake: AIFake, how: str) -> None:
    ai_fake.answer = {"ok": True}
    ai_fake.fail_with = UnusableAnswer("refused")
    failure(UnusableAnswer, how)

    ai_fake.fail_with = None

    assert call(how) == {"ok": True}


@both
def test_exhausted_credits_are_a_402(ai_fake: AIFake, how: str) -> None:
    ai_fake.answer = {"ok": True}
    ai_fake.credits_exhausted = True

    assert failure(InsufficientCredits, how).reason == "insufficient_credits"
    assert (ai_fake.calls, ai_fake.reservations) == ([], [])


@both
@pytest.mark.parametrize("prompt", ["", [Image(bytes(3_750_001), "image/png")]])
def test_a_bad_prompt_is_refused(ai_fake: AIFake, how: str, prompt: Any) -> None:
    ai_fake.answer = {"ok": True}

    failure(ValueError, how, prompt=prompt)

    assert (ai_fake.calls, ai_fake.reservations) == ([], [])


@both
def test_metadata_is_shown_as_it_would_be_sent(ai_fake: AIFake, how: str) -> None:
    ai_fake.answer = {"ok": True}
    pk = uuid.uuid4()

    call(how, metadata={"user_id": pk, "object_id": 7})
    for metadata in BAD_METADATA:
        assert "'object_id'" in str(failure(ValueError, how, metadata=metadata))

    [made] = ai_fake.calls
    assert made.metadata == {"user_id": str(pk), "object_id": 7}
    assert len(ai_fake.reservations) == 1


@both
def test_a_schema_that_bedrock_would_refuse(ai_fake: AIFake, how: str) -> None:
    ai_fake.answer = {"ok": True}

    error = failure(ValueError, how, output={"type": ["object", "null"]})

    assert "additionalProperties" in str(error)
    assert (ai_fake.calls, ai_fake.reservations) == ([], [])


def test_a_bad_action_or_residency_still_fails(
    ai_fake: AIFake, settings: Settings
) -> None:
    ai_fake.answer = {"ok": True}

    with pytest.raises(AIUnavailable, match="invalid_action"):
        call("run", action(budget_tier="huge"))
    settings.HYPERSCALE_AI_RESIDENCY = "uk"
    with pytest.raises(AIUnavailable, match="residency_too_wide"):
        call("run", action(residency="eu"))
    settings.HYPERSCALE_AI_RESIDENCY = "us"
    with pytest.raises(AIUnavailable, match="no_model_setting"):
        call("run")


def test_a_configured_setting_is_never_read(
    ai_fake: AIFake, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[Any] = []

    def client(*args: Any, **kwargs: Any) -> None:
        made.append(args)

    ssm_client.cache_clear()
    monkeypatch.setattr("boto3.client", client)
    monkeypatch.setattr("hyperscale.ai.config.central_setting", SettingCache())
    settings.DEBUG = True
    settings.HYPERSCALE_AI_RESIDENCY = "eu"
    settings.HYPERSCALE_AI_PARAMETER = "/example/ai/test"
    ai_fake.answer = {"ok": True}

    call("run")
    settings.HYPERSCALE_AI_CONFIG_FILE = "/nowhere"
    call("run")

    key = "bedrock:eu.anthropic.fake-balanced"
    assert [r.model_key for r in ai_fake.reservations] == [key, key]
    assert made == []


def test_it_beats_the_apps_own_fake(ai_fake: AIFake, settings: Settings) -> None:
    settings.DEBUG = True
    settings.HYPERSCALE_AI_FAKE = "nowhere.to_be_found"
    ai_fake.answer = {"ok": True}

    assert call("run") == {"ok": True}
    assert len(ai_fake.reservations) == 1


# What the fixture does to a test is seen from outside, in a pytest of its own.


@pytest.fixture
def app(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> pytest.Pytester:
    """A project that has set nothing, and only has the library installed."""
    pytester.makepyfile(app_settings="INSTALLED_APPS = ['hyperscale.ai']")
    pytester.makeini("[pytest]\nDJANGO_SETTINGS_MODULE = app_settings\npythonpath = .")
    monkeypatch.setenv("DJANGO_SETTINGS_MODULE", "app_settings")
    return pytester


APP = """
import asyncio, pytest
from hyperscale.ai import Action, AIError, arun, run

DRAFT = Action("draft", model_class="balanced", budget_tier="small")
SCHEMA = {"type": "object", "required": ["ok"]}
ASK = {"instructions": "", "prompt": "a", "output": SCHEMA}

def call(how):
    try:
        if how == "run":
            return run(DRAFT, **ASK)
        return asyncio.run(arun(DRAFT, **ASK))
    except AIError:
        pass  # as a view would
"""


def test_the_fixture_is_there_once_installed(app: pytest.Pytester) -> None:
    app.makepyfile(
        APP + "def test_it(ai_fake):\n"
        "    ai_fake.answer = {'ok': True}\n"
        "    assert call('run') == {'ok': True}\n"
    )

    ran = app.runpytest_subprocess("-W", "error", timeout=60)

    ran.assert_outcomes(passed=1)


def test_ai_fake_fails_on_an_unclosed_reservation(app: pytest.Pytester) -> None:
    app.makepyfile(
        APP + "def test_it(ai_fake):\n"
        "    loop = asyncio.new_event_loop()\n"
        "    def answer(action, prompt):\n"
        "        loop.stop()  # before it can settle\n"
        "        return {'ok': True}\n"
        "    ai_fake.answer = answer\n"
        "    task = loop.create_task(arun(DRAFT, **ASK))\n"
        "    loop.run_forever()\n"
        "    assert [r.outcome for r in ai_fake.reservations] == ['open']\n"
    )

    ran = app.runpytest_subprocess(timeout=60)

    ran.assert_outcomes(passed=1, errors=1)
    ran.stdout.fnmatch_lines(["*Never settled or cancelled: *FakeReservation*"])


@both
@pytest.mark.parametrize(
    "answer,said",
    [
        ("None", "Set ai_fake.answer*"),
        ("['a']", "*must be a dict*not list*"),
        ("lambda action, prompt: 'a'", "*must be a dict*not str*"),
        ("{'why': 1}", "*has no 'ok'*"),
        ("{'ok': object()}", "*TypeError*not JSON serializable*"),
        ("lambda action, prompt: {}['key']", "*KeyError: 'key'*"),
        ("lambda action, prompt: pytest.fail('my own')", "*my own*"),
    ],
)
def test_a_mistake_in_the_test_fails_it(
    app: pytest.Pytester, how: str, answer: str, said: str
) -> None:
    """Even when the app catches every AIError."""
    app.makepyfile(
        APP + f"def test_it(ai_fake):\n    ai_fake.answer = {answer}\n    call({how!r})"
    )

    ran = app.runpytest_subprocess(timeout=60)

    assert ran.ret == 1
    ran.stdout.fnmatch_lines([f"E *{said}"])


def test_the_plugin_loads_nothing_heavy() -> None:
    code = (
        "import sys, hyperscale.ai.testing\n"
        "from django.conf import settings\n"
        "heavy = [m for m in ('boto3', 'pydantic_ai') if m in sys.modules]\n"
        "print(heavy, settings.configured)"
    )
    env = {k: v for k, v in os.environ.items() if k != "DJANGO_SETTINGS_MODULE"}

    ran = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )

    assert ran.stdout == "[] False\n"
