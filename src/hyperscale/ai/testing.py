"""The `ai_fake` pytest fixture, which pytest finds by itself.

pytest loads this before any settings, so it imports nothing slow.
"""

import uuid
from collections.abc import Callable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from typing import cast
from typing import Literal

import pytest

from hyperscale.ai import bedrock
from hyperscale.ai import calls
from hyperscale.ai import config
from hyperscale.ai import credits
from hyperscale.ai.actions import Action
from hyperscale.ai.bedrock import NoAnswer
from hyperscale.ai.bedrock import Reply
from hyperscale.ai.bedrock import Request
from hyperscale.ai.bedrock import Usage
from hyperscale.ai.calls import Call
from hyperscale.ai.config import ModelChoice
from hyperscale.ai.content import Part
from hyperscale.ai.credits import CreditServiceError
from hyperscale.ai.credits import Reservation
from hyperscale.ai.errors import AIError
from hyperscale.ai.errors import AIUnavailable
from hyperscale.ai.errors import InsufficientCredits
from hyperscale.ai.errors import UnusableAnswer
from hyperscale.ai.fakes import whole_reply

type Answer = dict[str, Any] | Callable[[Action, Sequence[Part]], dict[str, Any]]


@dataclass
class FakeReservation:
    model_key: str
    tier: str
    outcome: Literal["open", "settled", "cancelled"] = "open"


class AIFake:
    """Plays the model and the credit service for one test.

    ``answer`` is what the model answers, or a function of the action and the
    prompt that returns it. It must be a dict that JSON can hold, with each field
    that a dict schema requires at its top level. The function may raise
    AIUnavailable or UnusableAnswer. ``fail_with`` makes every call fail in that
    way instead.
    """

    def __init__(self) -> None:
        self.answer: Answer | None = None
        self.fail_with: AIError | None = None
        self.credits_exhausted = False
        self.calls: list[Call] = []
        self.reservations: list[FakeReservation] = []
        # The reason to give for each stop that `_unusable` makes up.
        self.stops = dict(calls.UNUSABLE_STOPS)
        self._by_id: dict[str, FakeReservation] = {}
        self._mistake: BaseException | None = None

    def reserve(
        self,
        *,
        operation: str,
        model_key: str,
        pricing_tier: str,
        metadata: Mapping[str, int | str],
    ) -> Reservation:
        if self.credits_exhausted or isinstance(self.fail_with, InsufficientCredits):
            raise CreditServiceError("insufficient_credits", status=402)
        key = str(uuid.uuid4())
        self._by_id[key] = FakeReservation(model_key, pricing_tier)
        self.reservations.append(self._by_id[key])
        return Reservation(key, 0, "", key)

    def settle(self, reservation: Reservation, **kwargs: Any) -> None:
        self._by_id[reservation.reservation_id].outcome = "settled"

    def cancel(self, reservation: Reservation) -> None:
        self._by_id[reservation.reservation_id].outcome = "cancelled"

    async def send(
        self, choice: ModelChoice, request: Request, *, stream: bool
    ) -> Reply:
        call = request.call
        assert call
        self.calls.append(call)
        try:
            return self._reply(call)
        except AIUnavailable as error:
            raise NoAnswer(error.reason) from None
        except UnusableAnswer as error:
            return self._unusable(error.reason)
        except (Exception, pytest.fail.Exception) as error:
            # An app may catch what this becomes, so `check` raises it again.
            self._mistake = self._mistake or error
            raise

    def _reply(self, call: Call) -> Reply:
        if self.fail_with:
            raise self.fail_with
        answer: object = self.answer
        if answer is None:
            pytest.fail("Set ai_fake.answer or ai_fake.fail_with before an AI call.")
        if callable(self.answer):
            answer = self.answer(call.action, call.prompt)
        if not isinstance(answer, dict):
            pytest.fail(
                "ai_fake.answer must be a dict, or a function that returns one, "
                f"not {type(answer).__name__}."
            )
        required = call.output.get("required") if isinstance(call.output, dict) else ()
        for name in required or ():
            if name not in answer:
                pytest.fail(
                    f"ai_fake.answer has no {name!r}, which the schema requires."
                )
        return whole_reply(cast("dict[str, Any]", answer))

    def _unusable(self, reason: str) -> Reply:
        stop = f"fake {reason}"
        self.stops[stop] = reason
        return Reply("", stop, Usage(0, 0, 0, 0), "fake")

    def check(self) -> None:
        """Fail the test for a mistake in it, or a reservation left open."""
        if self._mistake:
            raise self._mistake
        still_open = [r for r in self.reservations if r.outcome == "open"]
        if still_open:
            pytest.fail(
                f"Never settled or cancelled: {still_open}. Is an `arun` still going?"
            )


@pytest.fixture
def ai_fake(monkeypatch: pytest.MonkeyPatch) -> Iterator[AIFake]:
    """The model and the credit service, played by the test. See AIFake."""
    fake = AIFake()
    # So no setting is read, and schemas are checked.
    monkeypatch.setattr(config, "uses_fake", lambda: True)
    monkeypatch.setattr(bedrock, "send", fake.send)
    monkeypatch.setattr(calls, "UNUSABLE_STOPS", fake.stops)
    for name in ("reserve", "settle", "cancel"):
        monkeypatch.setattr(credits, name, getattr(fake, name))
    yield fake
    fake.check()
