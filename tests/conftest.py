import pytest

from hyperscale.ai.actions import Action


@pytest.fixture(autouse=True)
def own_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Actions a test defines are gone when it ends."""
    registry: list[Action] = []
    monkeypatch.setattr("hyperscale.ai.actions._registry", registry)
