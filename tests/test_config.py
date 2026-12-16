import json
import logging
import os
import subprocess
import sys
import threading
from collections.abc import Callable
from collections.abc import Iterator
from concurrent.futures import as_completed
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait
from itertools import islice
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import ClientError
from pytest_django.fixtures import Settings

from hyperscale.ai import Action
from hyperscale.ai import AIUnavailable
from hyperscale.ai import config
from hyperscale.ai.actions import ModelClass
from hyperscale.ai.actions import Residency
from hyperscale.ai.config import choose_model
from hyperscale.ai.config import ModelChoice
from hyperscale.ai.config import SettingCache
from hyperscale.ai.config import ssm_client

PARAMETER = "/example/ai/test"
PREFIXES = {"global": "global.", "eu": "eu.", "uk": ""}
FAMILIES = {"economy": "haiku", "balanced": "sonnet", "flagship": "opus"}


def document(**settings: Any) -> dict[str, Any]:
    """A good document, with the same `settings` beside every model."""
    return {
        "version": 1,
        "models": {
            model_class: {
                residency: {
                    "model": f"bedrock:{prefix}anthropic.claude-{family}-5-5",
                    "settings": dict(settings),
                }
                for residency, prefix in PREFIXES.items()
            }
            for model_class, family in FAMILIES.items()
        },
    }


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class FakeSSM:
    """Answers GetParameter with `value`, or raises `error`."""

    def __init__(self) -> None:
        self.value = json.dumps(document(cache=True))
        self.error: Exception | None = None
        self.calls: list[str] = []
        self.open = threading.Event()
        self.open.set()

    def get_parameter(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs["Name"])
        assert self.open.wait(timeout=10)
        if self.error is not None:
            raise self.error
        return {"Parameter": {"Name": kwargs["Name"], "Value": self.value}}


def throttled() -> ClientError:
    return ClientError(
        {"Error": {"Code": "ThrottlingException", "Message": "canary"}}, "GetParameter"
    )


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(config, "central_setting", SettingCache(clock=clock))
    return clock


@pytest.fixture(autouse=True)
def ssm(monkeypatch: pytest.MonkeyPatch, settings: Settings, clock: Clock) -> FakeSSM:
    fake = FakeSSM()
    monkeypatch.setattr(config, "ssm_client", lambda: fake)
    settings.HYPERSCALE_AI_PARAMETER = PARAMETER
    settings.HYPERSCALE_AI_RESIDENCY = "global"
    return fake


def action(
    residency: Residency | None = None, model_class: ModelClass = "balanced"
) -> Action:
    return Action(
        "draft", model_class=model_class, budget_tier="small", residency=residency
    )


def unavailable() -> str:
    with pytest.raises(AIUnavailable) as refused:
        choose_model(action())
    return refused.value.reason


def failures(caplog: pytest.LogCaptureFixture) -> list[dict[str, Any]]:
    """What each `ai.setting_refresh_failed` record says."""
    records = [r for r in caplog.records if r.message == "ai.setting_refresh_failed"]
    assert all(r.levelno == logging.ERROR and not r.exc_info for r in records)
    fields = ("source", "error", "error_code", "entry")
    return [{f: r.__dict__[f] for f in fields} for r in records]


def test_picks_by_class_and_residency(settings: Settings, ssm: FakeSSM) -> None:
    settings.HYPERSCALE_AI_RESIDENCY = "eu"

    assert choose_model(action()) == ModelChoice(
        model_key="bedrock:eu.anthropic.claude-sonnet-5-5",
        model_id="eu.anthropic.claude-sonnet-5-5",
        residency="eu",
        thinking=None,
        cache=True,
    )
    economy = choose_model(action(model_class="economy"))
    assert economy.model_key == "bedrock:eu.anthropic.claude-haiku-5-5"
    flagship = choose_model(action(model_class="flagship"))
    assert flagship.model_key == "bedrock:eu.anthropic.claude-opus-5-5"
    assert ssm.calls == [PARAMETER]


def test_action_residency_beats_the_apps() -> None:
    choice = choose_model(action("uk"))

    assert choice.model_key == "bedrock:anthropic.claude-sonnet-5-5"
    assert choice.residency == "uk"


def test_action_wider_than_its_app_is_refused(settings: Settings) -> None:
    settings.HYPERSCALE_AI_RESIDENCY = "uk"

    with pytest.raises(AIUnavailable) as refused:
        choose_model(action("global"))

    assert refused.value.reason == "residency_too_wide"


@pytest.mark.parametrize("thinking", ["low", "medium", "high"])
def test_thinking_comes_from_the_setting(ssm: FakeSSM, thinking: str) -> None:
    ssm.value = json.dumps(document(thinking=thinking))

    choice = choose_model(action())

    assert (choice.thinking, choice.cache) == (thinking, False)


def test_settings_may_be_left_out(ssm: FakeSSM) -> None:
    value = document()
    del value["models"]["balanced"]["global"]["settings"]
    ssm.value = json.dumps(value)

    choice = choose_model(action())

    assert (choice.thinking, choice.cache) == (None, False)


@pytest.mark.parametrize(
    "residency,model_id",
    [
        ("uk", "anthropic.claude-haiku-4-5-20251001-v1:0"),
        ("uk", "amazon.nova-pro-v1:0"),
        ("eu", "eu.mistral.pixtral-large-2502-v1:0"),
        ("global", "global.cohere.embed-v4:0"),
    ],
)
def test_known_suppliers_are_accepted(
    ssm: FakeSSM, residency: Residency, model_id: str
) -> None:
    ssm.value = json.dumps(with_model(residency, f"bedrock:{model_id}")())

    assert choose_model(action(residency)).model_id == model_id


def test_an_invalid_action_is_unavailable(ssm: FakeSSM) -> None:
    misspelt: Any = "ballanced"

    with pytest.raises(AIUnavailable) as refused:
        choose_model(action(model_class=misspelt))

    assert refused.value.reason == "invalid_action"
    assert ssm.calls == []


def test_cached_for_60_seconds(ssm: FakeSSM, clock: Clock) -> None:
    choose_model(action())
    ssm.value = json.dumps(document(cache=False))

    clock.now += 59
    assert choose_model(action()).cache is True
    assert len(ssm.calls) == 1

    clock.now += 2
    assert choose_model(action()).cache is False
    assert len(ssm.calls) == 2


def test_failed_refresh_keeps_the_last_good_value(
    ssm: FakeSSM, clock: Clock, caplog: pytest.LogCaptureFixture
) -> None:
    before = choose_model(action())
    ssm.error = throttled()

    clock.now += 61
    assert choose_model(action()) == before
    assert failures(caplog) == [
        {
            "source": PARAMETER,
            "error": "ClientError",
            "error_code": "ThrottlingException",
            "entry": None,
        }
    ]
    assert "canary" not in caplog.text

    # The next try waits a full 60 seconds too.
    clock.now += 59
    assert choose_model(action()) == before
    assert len(ssm.calls) == 2

    ssm.error = None
    ssm.value = json.dumps(document(cache=False))
    clock.now += 2
    assert choose_model(action()).cache is False


def without_class() -> dict[str, Any]:
    bad = document()
    del bad["models"]["flagship"]
    return bad


def without_residency() -> dict[str, Any]:
    bad = document()
    del bad["models"]["economy"]["eu"]
    return bad


def with_model(residency: str, model: object) -> Callable[[], dict[str, Any]]:
    def build() -> dict[str, Any]:
        bad = document()
        bad["models"]["balanced"][residency]["model"] = model
        return bad

    return build


def with_settings(value: object) -> Callable[[], dict[str, Any]]:
    def build() -> dict[str, Any]:
        bad = document()
        bad["models"]["balanced"]["uk"]["settings"] = value
        return bad

    return build


def with_entry_key(name: str, value: object) -> Callable[[], dict[str, Any]]:
    def build() -> dict[str, Any]:
        bad = document()
        bad["models"]["balanced"]["uk"][name] = value
        return bad

    return build


# A profile in London that sends calls anywhere. The account is made up.
GLOBAL_PROFILE_ARN = (
    "bedrock:arn:aws:bedrock:eu-west-2:000000000000:"
    "inference-profile/global.anthropic.claude-sonnet-5-5"
)
US_ARN = "bedrock:arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-x"

GLOBAL_MODEL = "models.balanced.global.model"
EU_MODEL = "models.balanced.eu.model"
UK_MODEL = "models.balanced.uk.model"
UK_SETTINGS = "models.balanced.uk.settings"


@pytest.mark.parametrize(
    "build,entry",
    [
        pytest.param(lambda: "{not json", "document", id="not_json"),
        pytest.param(lambda: "[]", "document", id="not_an_object"),
        pytest.param(lambda: document() | {"version": 2}, "version", id="version_2"),
        pytest.param(lambda: document() | {"version": True}, "version", id="true"),
        pytest.param(lambda: {"version": 1}, "models", id="no_models"),
        pytest.param(without_class, "models.flagship", id="no_flagship"),
        pytest.param(without_residency, "models.economy.eu", id="no_economy_eu"),
        pytest.param(
            with_model("uk", "bedrock:global.anthropic.claude-sonnet-5-5"),
            UK_MODEL,
            id="global_under_uk",
        ),
        pytest.param(
            with_model("uk", "bedrock:eu.anthropic.claude-sonnet-5-5"),
            UK_MODEL,
            id="eu_under_uk",
        ),
        pytest.param(
            with_model("uk", "bedrock:us.anthropic.claude-sonnet-5-5"),
            UK_MODEL,
            id="us_under_uk",
        ),
        pytest.param(
            with_model("uk", "bedrock:apac.anthropic.claude-sonnet-5-5"),
            UK_MODEL,
            id="apac_under_uk",
        ),
        pytest.param(
            with_model("uk", "bedrock:jp.anthropic.claude-sonnet-5-5"),
            UK_MODEL,
            id="jp_under_uk",
        ),
        pytest.param(
            with_model("uk", "bedrock:au.anthropic.claude-sonnet-5-5"),
            UK_MODEL,
            id="au_under_uk",
        ),
        pytest.param(
            with_model("eu", "bedrock:anthropic.claude-sonnet-5-5"),
            EU_MODEL,
            id="bare_under_eu",
        ),
        pytest.param(
            with_model("global", "bedrock:eu.anthropic.claude-sonnet-5-5"),
            GLOBAL_MODEL,
            id="eu_under_global",
        ),
        pytest.param(
            with_model("uk", "anthropic:claude-sonnet-5-5"),
            UK_MODEL,
            id="another_provider",
        ),
        pytest.param(
            with_model("uk", GLOBAL_PROFILE_ARN), UK_MODEL, id="global_arn_under_uk"
        ),
        pytest.param(
            with_model("global", GLOBAL_PROFILE_ARN),
            GLOBAL_MODEL,
            id="arn_under_global",
        ),
        pytest.param(with_model("uk", US_ARN), UK_MODEL, id="us_arn_under_uk"),
        pytest.param(
            with_model("uk", "bedrock:ca.anthropic.claude-sonnet-5-5"),
            UK_MODEL,
            id="ca_under_uk",
        ),
        pytest.param(
            with_model("uk", "bedrock:us-gov.anthropic.claude-sonnet-5-5"),
            UK_MODEL,
            id="us_gov_under_uk",
        ),
        pytest.param(
            with_model("global", "bedrock:global.eu.anthropic.x"),
            GLOBAL_MODEL,
            id="eu_inside_global",
        ),
        pytest.param(
            with_model("eu", "bedrock:eu.newcomer.model-1"),
            EU_MODEL,
            id="unknown_supplier",
        ),
        pytest.param(
            with_model("uk", "bedrock:anthropic.claude/../x"), UK_MODEL, id="slash"
        ),
        pytest.param(with_model("uk", "bedrock:anthropic"), UK_MODEL, id="no_model"),
        pytest.param(with_model("uk", "bedrock:"), UK_MODEL, id="empty_model"),
        pytest.param(with_model("uk", None), UK_MODEL, id="null_model"),
        pytest.param(
            with_settings({"temperature": 1}),
            f"{UK_SETTINGS}.temperature",
            id="unknown_setting",
        ),
        pytest.param(
            with_settings({"max_tokens": 4000}),
            f"{UK_SETTINGS}.max_tokens",
            id="max_tokens",
        ),
        pytest.param(
            with_settings({"cache": "1h"}), f"{UK_SETTINGS}.cache", id="cache_1h"
        ),
        pytest.param(
            with_settings({"thinking": "max"}),
            f"{UK_SETTINGS}.thinking",
            id="thinking_max",
        ),
        pytest.param(with_settings(None), UK_SETTINGS, id="null_settings"),
        pytest.param(
            with_entry_key("max_tokens", 4000),
            "models.balanced.uk.max_tokens",
            id="max_tokens_beside_model",
        ),
        pytest.param(
            with_entry_key("setings", {"cache": True}),
            "models.balanced.uk.setings",
            id="misspelt_settings",
        ),
    ],
)
def test_invalid_refresh_keeps_the_last_good_value(
    ssm: FakeSSM,
    clock: Clock,
    caplog: pytest.LogCaptureFixture,
    build: Callable[[], object],
    entry: str,
) -> None:
    before = choose_model(action())
    bad = build()
    ssm.value = bad if isinstance(bad, str) else json.dumps(bad)

    clock.now += 61

    assert choose_model(action()) == before
    assert len(ssm.calls) == 2
    assert failures(caplog) == [
        {
            "source": PARAMETER,
            "error": "InvalidSetting",
            "error_code": None,
            "entry": entry,
        }
    ]


def test_nothing_cached_is_unavailable(
    ssm: FakeSSM, clock: Clock, caplog: pytest.LogCaptureFixture
) -> None:
    ssm.error = throttled()
    assert unavailable() == "no_model_setting"
    assert len(failures(caplog)) == 1

    # An outage costs one slow call every 5 seconds, not one a request.
    ssm.error = None
    clock.now += 4
    assert unavailable() == "no_model_setting"
    assert len(ssm.calls) == 1

    clock.now += 2
    assert choose_model(action()).model_id == "global.anthropic.claude-sonnet-5-5"


def test_no_parameter_is_unavailable_without_calling_ssm(
    settings: Settings, ssm: FakeSSM, caplog: pytest.LogCaptureFixture
) -> None:
    settings.HYPERSCALE_AI_PARAMETER = ""

    assert unavailable() == "no_model_setting"
    assert ssm.calls == []
    assert [f["error"] for f in failures(caplog)] == ["ImproperlyConfigured"]


@pytest.fixture
def fresh_ssm_client() -> Iterator[None]:
    """Leave no client made with dummy keys behind."""
    ssm_client.cache_clear()
    yield
    ssm_client.cache_clear()


@pytest.mark.usefixtures("fresh_ssm_client")
def test_the_ssm_client_is_in_london_and_gives_up_quickly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Keep botocore away from the developer's own AWS profile.
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", "/dev/null")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")

    client = ssm_client()
    made: Any = client.meta.config

    assert client.meta.region_name == config.REGION == "eu-west-2"
    assert (made.connect_timeout, made.read_timeout) == (2, 3)
    assert made.retries["total_max_attempts"] == 1


def test_local_file_only_in_debug(
    settings: Settings, ssm: FakeSSM, clock: Clock, tmp_path: Path
) -> None:
    local = tmp_path / "models.json"
    local.write_text(json.dumps(document(thinking="high")))
    settings.HYPERSCALE_AI_CONFIG_FILE = str(local)

    settings.DEBUG = False
    assert choose_model(action()).thinking is None
    assert len(ssm.calls) == 1

    settings.DEBUG = True
    clock.now += 61
    assert choose_model(action()).thinking == "high"
    assert len(ssm.calls) == 1


def test_a_bad_local_file_is_refused_like_a_bad_parameter(
    settings: Settings, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    local = tmp_path / "models.json"
    local.write_text(json.dumps(without_class()))
    settings.HYPERSCALE_AI_CONFIG_FILE = str(local)
    settings.DEBUG = True

    assert unavailable() == "no_model_setting"
    assert failures(caplog) == [
        {
            "source": "HYPERSCALE_AI_CONFIG_FILE",
            "error": "InvalidSetting",
            "error_code": None,
            "entry": "models.flagship",
        }
    ]


def test_one_thread_refreshes_while_others_use_the_old_value(
    ssm: FakeSSM, clock: Clock
) -> None:
    choose_model(action())
    ssm.value = json.dumps(document(cache=False))
    clock.now += 61
    ssm.open.clear()

    with ThreadPoolExecutor(8) as pool:
        calls = [pool.submit(lambda: choose_model(action()).cache) for _ in range(8)]
        try:
            # Seven finish while the fetch is still blocked.
            waited = [c.result() for c in islice(as_completed(calls, timeout=5), 7)]
            still_running = [c for c in calls if not c.done()]
        finally:
            ssm.open.set()

    assert waited == [True] * 7
    assert [c.result() for c in still_running] == [False]
    assert len(ssm.calls) == 2


@pytest.mark.parametrize("error", [None, throttled()], ids=["fetched", "failed"])
def test_with_nothing_cached_threads_wait_for_one_fetch(
    ssm: FakeSSM, error: Exception | None
) -> None:
    ssm.error = error
    ssm.open.clear()

    def choose() -> str:
        try:
            return choose_model(action()).model_id
        except AIUnavailable as exc:
            return exc.reason

    with ThreadPoolExecutor(8) as pool:
        calls = [pool.submit(choose) for _ in range(8)]
        try:
            # None finishes, with a result or an error, before the fetch does.
            early = wait(calls, timeout=0.2).done
        finally:
            ssm.open.set()

    expected = "no_model_setting" if error else "global.anthropic.claude-sonnet-5-5"
    assert early == set()
    assert [c.result() for c in calls] == [expected] * 8
    assert len(ssm.calls) == 1


FORK_DURING_REFRESH = """
import json, os, signal, sys, threading, time
from django.conf import settings
from hyperscale.ai import config
from tests.test_config import document

parent, refreshing, now = os.getpid(), threading.Event(), [0]
settings.HYPERSCALE_AI_PARAMETER = "/example/ai/test"
config.central_setting = config.SettingCache(clock=lambda: now[0])

class SSM:
    cache, slow = False, False

    def get_parameter(self, **kwargs):
        if self.slow and os.getpid() == parent:
            refreshing.set()
            time.sleep(60)
        return {"Parameter": {"Value": json.dumps(document(cache=self.cache))}}

ssm = SSM()
config.ssm_client = lambda: ssm
if sys.argv[1] == "later":
    config.central_setting.get()
    now[0] = 61
ssm.cache = ssm.slow = True
threading.Thread(target=config.central_setting.get, daemon=True).start()
refreshing.wait()
child = os.fork()
if child == 0:
    signal.alarm(5)
    models = config.central_setting.get()
    os._exit(0 if models["balanced", "global"].cache else 1)
sys.exit(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]))
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
@pytest.mark.parametrize("which", ["first", "later"])
def test_a_process_forked_during_a_refresh_does_its_own(which: str) -> None:
    ran = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", FORK_DURING_REFRESH, which], timeout=30
    )

    assert ran.returncode == 0
