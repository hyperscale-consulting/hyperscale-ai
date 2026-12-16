import os

import pytest
from pytest_django.fixtures import Settings

from hyperscale.ai.actions import Action
from tests.stubs import FakeAWS
from tests.stubs import FakeCredits


@pytest.fixture(autouse=True)
def own_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Actions a test defines are gone when it ends."""
    registry: list[Action] = []
    monkeypatch.setattr("hyperscale.ai.actions._registry", registry)


@pytest.fixture(autouse=True)
def own_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test, nor a process it starts, looks for a developer's AWS credentials."""
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "dummy-id")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "dummy-secret")
    monkeypatch.setenv("AWS_CONFIG_FILE", os.devnull)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", os.devnull)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")


@pytest.fixture
def aws(monkeypatch: pytest.MonkeyPatch) -> FakeAWS:
    fake = FakeAWS()
    monkeypatch.setattr("hyperscale.ai.bedrock.aws_session", lambda: fake.session)
    return fake


@pytest.fixture
def credit_service(monkeypatch: pytest.MonkeyPatch, settings: Settings) -> FakeCredits:
    fake = FakeCredits()
    monkeypatch.setattr("requests.request", fake)
    settings.CREDIT_SERVICE_BASE_URL = "https://credits.invalid"
    settings.CREDIT_SERVICE_API_KEY = "canary-key"
    return fake
