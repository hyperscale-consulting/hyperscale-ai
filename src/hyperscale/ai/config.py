"""Choose a model from the central setting.

The setting is a JSON document in an SSM parameter. A bad or unreachable
setting must not break a running app, so the last good one is kept.
"""

import json
import logging
import math
import os
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any
from typing import cast
from typing import TYPE_CHECKING

from django.conf import settings
from django.core.exceptions import ImproperlyConfigured

from hyperscale.ai.actions import Action
from hyperscale.ai.actions import effective_residency
from hyperscale.ai.actions import Effort
from hyperscale.ai.actions import EFFORTS
from hyperscale.ai.actions import MODEL_CLASSES
from hyperscale.ai.actions import ModelClass
from hyperscale.ai.actions import RESIDENCIES
from hyperscale.ai.actions import Residency
from hyperscale.ai.errors import AIUnavailable

if TYPE_CHECKING:
    from mypy_boto3_ssm import SSMClient

logger = logging.getLogger(__name__)

REFRESH_SECONDS = 60
# How soon to try again when there is no earlier value to use.
EMPTY_RETRY_SECONDS = 5

# London. A model ID with no route prefix runs in the client's own region, so
# every AWS client must use this one for `uk` to mean the UK.
REGION = "eu-west-2"

PROVIDER = "bedrock:"
# A model ID, and never an ARN: an ARN can name a profile on a wider route.
MODEL_ID = re.compile(r"(?!arn:)[a-z0-9][a-z0-9.:-]*")
# An allow-list, so a route prefix we haven't heard of is refused.
SUPPLIERS = (
    "anthropic",
    "amazon",
    "cohere",
    "google",
    "meta",
    "mistral",
    "openai",
    "qwen",
)


@dataclass(frozen=True)
class ModelChoice:
    model_key: str  # "bedrock:global.anthropic.claude-sonnet-5-5"
    model_id: str  # the part after "bedrock:"
    residency: Residency
    thinking: Effort | None
    cache: bool


type Models = dict[tuple[ModelClass, Residency], ModelChoice]


class InvalidSetting(ValueError):
    """The document is wrong at ``entry``. Never holds the value found there."""

    def __init__(self, entry: str) -> None:
        super().__init__(entry)
        self.entry = entry


def choose_model(action: Action) -> ModelChoice:
    """The model for this action. May fetch the setting, so it can block."""
    if uses_fake():
        return _choose_for_a_fake(action)
    residency = effective_residency(action)
    return central_setting.get()[action.model_class, residency]


def uses_fake() -> bool:
    """Whether the app's development fake answers calls, and credits are faked.

    The `ai_fake` pytest fixture replaces this, to say yes.
    """
    fake = getattr(settings, "HYPERSCALE_AI_FAKE", "")
    return bool(settings.DEBUG and fake and not (_local_file() or _parameter()))


def _choose_for_a_fake(action: Action) -> ModelChoice:
    """A model that can't be mistaken for a real one. No setting is read.

    It refuses the same actions as for real, but the app needs no residency.
    """
    residency = effective_residency(action, unset="global")
    model_id = f"{_route(residency)}anthropic.fake-{action.model_class}"
    return ModelChoice(PROVIDER + model_id, model_id, residency, None, False)


class SettingCache:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._refreshing = threading.Lock()
        self._models: Models | None = None
        self._refresh_at = -math.inf

    def get(self) -> Models:
        """The last good setting, refreshed first if it is due.

        One thread refreshes. The others carry on with the old value, or wait
        for the new one if there is no old value.
        """
        if self._is_due() and self._refreshing.acquire(blocking=self._models is None):
            try:
                # Another thread may have refreshed while this one waited.
                if self._is_due():
                    self._refresh()
            finally:
                self._refreshing.release()
        if self._models is None:
            raise AIUnavailable("no_model_setting")
        return self._models

    def replace_lock(self) -> None:
        """For a forked process: the thread that held it may not be there."""
        self._refreshing = threading.Lock()

    def _is_due(self) -> bool:
        return self._clock() >= self._refresh_at

    def _refresh(self) -> None:
        try:
            self._models = parse_models(_read_document())
        except Exception as exc:
            _log_failure(exc)
        wait = EMPTY_RETRY_SECONDS if self._models is None else REFRESH_SECONDS
        self._refresh_at = self._clock() + wait


central_setting = SettingCache()

if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=lambda: central_setting.replace_lock())


@cache
def ssm_client() -> SSMClient:
    import boto3
    from botocore.config import Config

    return boto3.client(  # pyright: ignore[reportUnknownMemberType]
        "ssm",
        region_name=REGION,
        config=Config(
            connect_timeout=2, read_timeout=3, retries={"total_max_attempts": 1}
        ),
    )


def _local_file() -> str:
    """A developer's own copy of the setting. Never used outside DEBUG."""
    if not settings.DEBUG:
        return ""
    return getattr(settings, "HYPERSCALE_AI_CONFIG_FILE", "")


def _parameter() -> str:
    return getattr(settings, "HYPERSCALE_AI_PARAMETER", "")


def _read_document() -> str:
    if path := _local_file():
        return Path(path).read_text()
    name = _parameter()
    if not name:
        raise ImproperlyConfigured("HYPERSCALE_AI_PARAMETER is empty")
    return ssm_client().get_parameter(Name=name)["Parameter"].get("Value", "")


def _log_failure(exc: Exception) -> None:
    """Log codes only: an exception's message can quote what it was given."""
    from botocore.exceptions import ClientError

    code = None
    if isinstance(exc, ClientError):
        code = exc.response.get("Error", {}).get("Code")
    logger.error(
        "ai.setting_refresh_failed",
        extra={
            "source": "HYPERSCALE_AI_CONFIG_FILE" if _local_file() else _parameter(),
            "error": type(exc).__name__,
            "error_code": code,
            "entry": exc.entry if isinstance(exc, InvalidSetting) else None,
        },
    )


def parse_models(text: str) -> Models:
    """Every model in the document. Raises InvalidSetting if any part is wrong."""
    try:
        parsed: object = json.loads(text)
    except ValueError:
        raise InvalidSetting("document") from None
    document = _object(parsed, "document")
    version = document.get("version")
    if type(version) is not int or version != 1:
        raise InvalidSetting("version")
    classes = _object(document.get("models"), "models")
    models: Models = {}
    for model_class in MODEL_CLASSES:
        path = f"models.{model_class}"
        routes = _object(classes.get(model_class), path)
        for residency in RESIDENCIES:
            models[model_class, residency] = _parse_choice(
                routes.get(residency), residency, f"{path}.{residency}"
            )
    return models


def _parse_choice(value: object, residency: Residency, path: str) -> ModelChoice:
    entry = _object(value, path)
    for name in entry:
        if name not in ("model", "settings"):
            raise InvalidSetting(f"{path}.{name}")
    model_key = entry.get("model")
    if not isinstance(model_key, str) or not model_key.startswith(PROVIDER):
        raise InvalidSetting(f"{path}.model")
    model_id = model_key.removeprefix(PROVIDER)
    if not _stays_within(model_id, residency):
        raise InvalidSetting(f"{path}.model")
    options = _object(entry.get("settings", {}), f"{path}.settings")
    for name, option in options.items():
        match name:
            case "thinking" if option in EFFORTS:
                pass
            case "cache" if isinstance(option, bool):
                pass
            case _:
                raise InvalidSetting(f"{path}.settings.{name}")
    return ModelChoice(
        model_key=model_key,
        model_id=model_id,
        residency=residency,
        thinking=options.get("thinking"),
        cache=options.get("cache", False),
    )


def _route(residency: Residency) -> str:
    """What a model ID starts with, to stay in this residency."""
    return "" if residency == "uk" else f"{residency}."


def _stays_within(model_id: str, residency: Residency) -> bool:
    """Whether the model ID is on the route for this residency, and no wider."""
    if not MODEL_ID.fullmatch(model_id):
        return False
    prefix = _route(residency)
    if not model_id.startswith(prefix):
        return False
    supplier, _, name = model_id.removeprefix(prefix).partition(".")
    return supplier in SUPPLIERS and bool(name)


def _object(value: object, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise InvalidSetting(path)
    return cast("dict[str, Any]", value)
