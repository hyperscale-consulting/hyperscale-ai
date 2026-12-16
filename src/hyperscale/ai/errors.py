from typing import ClassVar


class AIError(Exception):
    """An AI call that gave no result.

    ``reason`` is a short code for logs and tests. It never holds text from a
    model. ``consumed`` says whether the customer was charged.
    """

    consumed: ClassVar[bool] = False

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class InsufficientCredits(AIError):
    """The customer doesn't have enough credits. The model wasn't called."""


class AIUnavailable(AIError):
    """The model gave no answer. Nothing was charged."""


class UnusableAnswer(AIError):
    """The model answered, and was paid for, but the answer can't be used."""

    consumed = True
