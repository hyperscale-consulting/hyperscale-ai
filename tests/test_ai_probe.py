import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from botocore.awsrequest import AWSResponse
from django.core.management import call_command
from django.core.management import CommandError
from pydantic import BaseModel
from pytest_django.fixtures import Settings

from hyperscale.ai import Action
from hyperscale.ai import UnusableAnswer
from hyperscale.ai.config import SettingCache
from tests.stubs import answered
from tests.stubs import delta
from tests.stubs import FakeAWS
from tests.stubs import FakeCredits
from tests.stubs import METADATA
from tests.stubs import refused
from tests.stubs import START
from tests.stubs import stopped
from tests.stubs import streamed
from tests.test_config import document

CANARY = "canary-content"
SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}}

type Probes = dict[str, Callable[[], dict[str, Any]]]


def probe(prompt: str = "hello", **options: Any) -> Callable[[], dict[str, Any]]:
    known = {"instructions": "Be brief.", "prompt": prompt, "output": SCHEMA}
    return lambda: known | options


def action(name: str) -> Action:
    return Action(name, model_class="balanced", budget_tier="small")


@pytest.fixture(autouse=True)
def setting(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "models.json"
    path.write_text(json.dumps(document()))
    settings.DEBUG = True
    settings.HYPERSCALE_AI_CONFIG_FILE = str(path)
    settings.HYPERSCALE_AI_RESIDENCY = "global"
    monkeypatch.setattr("hyperscale.ai.config.central_setting", SettingCache())


@pytest.fixture(autouse=True)
def no_credit_calls(credit_service: FakeCredits) -> Any:
    yield
    assert credit_service.calls == []


@pytest.fixture
def probes(monkeypatch: pytest.MonkeyPatch, settings: Settings) -> Probes:
    """The app's `PROBES`, for a test to fill in."""
    module: Any = ModuleType("app_probes")
    probes: Probes = {}
    module.PROBES = probes
    monkeypatch.setitem(sys.modules, "app_probes", module)
    settings.HYPERSCALE_AI_PROBES = "app_probes"
    return probes


@pytest.fixture
def run_probe(capsys: pytest.CaptureFixture[str]) -> Callable[..., tuple[str, str]]:
    """Runs the command. Returns what it printed, and its error or ""."""

    def run(*args: str) -> tuple[str, str]:
        error = ""
        try:
            call_command("ai_probe", *args)
        except CommandError as raised:
            assert raised.returncode == 1
            error = str(raised)
        printed = capsys.readouterr()
        assert CANARY not in printed.out + printed.err + error
        return printed.out, error

    return run


type RunProbe = Callable[..., tuple[str, str]]


def sent_texts(aws: FakeAWS) -> list[str]:
    sent: Any = aws.requests
    bodies = [json.loads(request.body) for request in sent]
    return [body["messages"][0]["content"][0]["text"] for body in bodies]


def test_probe_reports_each_action(
    aws: FakeAWS, probes: Probes, run_probe: RunProbe
) -> None:
    for name in ("draft_a", "draft_b", "draft_c"):
        action(name)
    probes.update(draft_a=probe("a"), draft_b=probe("b"), draft_c=probe("c"))
    aws.answer = lambda: (
        refused(403, "AccessDeniedException", CANARY)
        if sent_texts(aws)[-1] == "b"
        else answered()
    )

    out, error = run_probe()

    assert out == "OK draft_a\nFAIL draft_b AccessDeniedException\nOK draft_c\n"
    assert error == "1 of 3 AI actions failed."
    assert sent_texts(aws) == ["a", "b", "c"]


def test_all_is_well(aws: FakeAWS, probes: Probes, run_probe: RunProbe) -> None:
    action("draft")
    probes["draft"] = probe()

    assert run_probe() == ("OK draft\n", "")
    assert aws.sent["inferenceConfig"] == {"maxTokens": 4000}


def test_probe_names_actions_with_no_probe(
    aws: FakeAWS, probes: Probes, run_probe: RunProbe
) -> None:
    for name in ("draft_a", "draft_b", "draft_c"):
        action(name)
    probes["draft_b"] = probe()

    out, error = run_probe()

    assert out == "NO PROBE draft_a\nOK draft_b\nNO PROBE draft_c\n"
    assert error == "2 of 3 AI actions failed."


class Answer(BaseModel):
    ok: bool


def refuse(answer: object) -> None:
    raise UnusableAnswer("no_drafts")


def bug(answer: dict[str, Any]) -> None:
    answer[CANARY]


def slow() -> AWSResponse:
    time.sleep(0.5)
    return answered()


@pytest.mark.parametrize(
    "answer,options,code",
    [
        (lambda: answered(CANARY), {}, "bad_json"),
        (lambda: answered("{", "max_tokens"), {}, "cut_off"),
        (lambda: answered(f'{{"ok": "{CANARY}"}}'), {"output": Answer}, "invalid_"),
        (answered, {"parse": refuse}, "no_drafts"),
        (answered, {"parse": bug}, "KeyError"),
        (answered, {"prompt": ""}, "ValueError"),
        (answered, {"promtp": CANARY}, "TypeError"),
        (answered, {"metadata": {"user_id": None}}, "ValueError"),
        (slow, {"timeout": 0.1}, "timeout"),
    ],
)
def test_each_failure_is_a_code(
    aws: FakeAWS,
    probes: Probes,
    run_probe: RunProbe,
    answer: Callable[[], AWSResponse],
    options: dict[str, Any],
    code: str,
) -> None:
    action("draft")
    probes["draft"] = probe(**options)
    aws.answer = answer

    out, error = run_probe()

    assert out.startswith(f"FAIL draft {code}")
    assert error


def test_a_probe_that_breaks_is_a_failure(
    aws: FakeAWS, probes: Probes, run_probe: RunProbe
) -> None:
    def broken() -> dict[str, Any]:
        raise FileNotFoundError(CANARY)

    action("draft_a")
    action("draft_b")
    probes.update(draft_a=broken, draft_b=probe())

    assert run_probe()[0] == "FAIL draft_a FileNotFoundError\nOK draft_b\n"


def test_an_unreadable_setting_is_a_failure(
    aws: FakeAWS, settings: Settings, probes: Probes, run_probe: RunProbe
) -> None:
    settings.HYPERSCALE_AI_CONFIG_FILE = "/nowhere"
    action("draft")
    probes["draft"] = probe()

    assert run_probe()[0] == "FAIL draft no_model_setting\n"
    assert aws.requests == []


def test_a_probe_for_no_action_is_a_failure(
    aws: FakeAWS, probes: Probes, run_probe: RunProbe
) -> None:
    action("draft")
    probes.update(draft=probe(), drafft=probe())

    out, error = run_probe()

    assert out == "OK draft\nFAIL drafft unknown_action\n"
    assert error


def test_one_action(aws: FakeAWS, probes: Probes, run_probe: RunProbe) -> None:
    for name in ("draft_a", "draft_b", "draft_c"):
        action(name)
    probes.update(draft_a=probe("a"), draft_b=probe("b"), stale=probe())

    assert run_probe("--action", "draft_b") == ("OK draft_b\n", "")
    assert sent_texts(aws) == ["b"]
    out, error = run_probe("--action", "draft_c")
    assert (out, bool(error)) == ("NO PROBE draft_c\n", True)


def test_one_action_that_is_unknown(
    aws: FakeAWS, probes: Probes, run_probe: RunProbe
) -> None:
    action("draft")
    probes["drafft"] = probe()

    out, error = run_probe("--action", "drafft")

    assert (out, "'drafft'" in error) == ("", True)
    assert aws.requests == []


def test_stream(aws: FakeAWS, probes: Probes, run_probe: RunProbe) -> None:
    action("draft")
    probes["draft"] = probe()
    aws.answer = lambda: streamed(START, delta("{}"), stopped(), METADATA)

    assert run_probe("--stream") == ("OK draft\n", "")

    [request] = aws.requests
    assert request.url.endswith("/converse-stream")


def test_the_slow_imports_come_out_of_no_timeout(
    aws: FakeAWS,
    probes: Probes,
    run_probe: RunProbe,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps: list[str] = []

    def answer() -> AWSResponse:
        steps.append("call")
        return answered()

    monkeypatch.setattr("hyperscale.ai.bedrock.warm", lambda: steps.append("warm"))
    aws.answer = answer
    action("draft")
    probes["draft"] = probe()

    run_probe()

    assert steps == ["warm", "call"]


def test_timeout_overrides_the_probes_own(
    aws: FakeAWS, probes: Probes, run_probe: RunProbe
) -> None:
    action("draft")
    probes["draft"] = probe(timeout=60)
    aws.answer = slow

    assert run_probe("--timeout", "0.1")[0] == "FAIL draft timeout\n"


@pytest.mark.parametrize("seconds", ["0", "541", "nan"])
def test_a_timeout_that_cannot_be_used(
    aws: FakeAWS, probes: Probes, run_probe: RunProbe, seconds: str
) -> None:
    action("draft")
    probes["draft"] = probe()

    out, error = run_probe("--timeout", seconds)

    assert (out, "540" in error) == ("", True)


def test_refuses_to_run_on_the_fake(
    aws: FakeAWS, settings: Settings, probes: Probes, run_probe: RunProbe
) -> None:
    settings.HYPERSCALE_AI_CONFIG_FILE = ""
    settings.HYPERSCALE_AI_FAKE = "tests.test_fakes.answer"
    action("draft")
    probes["draft"] = probe()

    out, error = run_probe()

    assert (out, "HYPERSCALE_AI_FAKE" in error) == ("", True)


def test_needs_probes(settings: Settings, run_probe: RunProbe) -> None:
    out, error = run_probe()

    assert (out, "HYPERSCALE_AI_PROBES" in error) == ("", True)


def test_no_actions_is_not_a_pass(probes: Probes, run_probe: RunProbe) -> None:
    out, error = run_probe()

    assert (out, bool(error)) == ("", True)


def test_actions_beside_views_are_found(
    aws: FakeAWS,
    settings: Settings,
    probes: Probes,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    run_probe: RunProbe,
) -> None:
    (tmp_path / "probe_urls.py").write_text(
        "from hyperscale.ai import Action\n"
        "Action('beside_a_view', model_class='balanced', budget_tier='small')\n"
        "urlpatterns = []\n"
    )
    monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])
    settings.ROOT_URLCONF = "probe_urls"

    assert run_probe()[0] == "NO PROBE beside_a_view\n"
