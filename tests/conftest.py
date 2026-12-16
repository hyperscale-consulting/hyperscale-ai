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
