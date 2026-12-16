"""Which schemas the fakes refuse, checked against what pydantic-ai really sends."""

import asyncio
import json
from collections.abc import Sequence
from typing import Any

import pytest
from pydantic import BaseModel
from pytest_django.fixtures import Settings

from hyperscale.ai import Action
from hyperscale.ai import arun
from hyperscale.ai import bedrock
from hyperscale.ai import run
from hyperscale.ai.bedrock import Request
from hyperscale.ai.content import Part
from tests.stubs import action
from tests.stubs import choice
from tests.stubs import FakeAWS

both = pytest.mark.parametrize("how", ["run", "arun"])

OPEN: dict[str, Any] = {"type": "object", "properties": {}}
CLOSED = OPEN | {"additionalProperties": False}
NULLABLE = OPEN | {"type": ["object", "null"]}
UNTYPED: dict[str, Any] = {"properties": {"a": {"type": "string"}}}


def holding(**properties: Any) -> dict[str, Any]:
    return {"type": "object", "properties": properties}


def list_of(items: dict[str, Any], kind: Any = "array") -> dict[str, Any]:
    return {"type": kind, "items": items}


class Line(BaseModel):
    amount: int


class Invoice(BaseModel):
    lines: list[Line]
    largest: Line | None


# Schemas with one object that pydantic-ai leaves open, by where it is.
LEFT_OPEN: dict[str, dict[str, Any]] = {
    "#": NULLABLE,
    "#/properties/a": holding(a=NULLABLE),
    "#/properties/b": holding(a=CLOSED, b=UNTYPED),
    "#/properties/c": holding(c=NULLABLE | {"additionalProperties": True}),
    "#/properties/d~1e": holding(**{"d/e": NULLABLE}),
    "#/properties/a/items": holding(a=list_of(UNTYPED)),
    "#/properties/a/prefixItems/1": holding(
        a={"type": "array", "prefixItems": [OPEN, NULLABLE]}
    ),
    "#/properties/a/properties/b": holding(a=holding(b=NULLABLE)),
    "#/properties/a/anyOf/1": holding(a={"anyOf": [{"type": "null"}, UNTYPED]}),
    "#/patternProperties/^a": {
        "type": "object",
        "patternProperties": {"^a": NULLABLE},
    },
    "#/$defs/Line": holding() | {"$defs": {"Line": NULLABLE}},
    "#/$defs/Line/properties/a": holding() | {"$defs": {"Line": holding(a=UNTYPED)}},
    # It doesn't look inside these, so even a plain object stays open.
    "#/properties/b/items": holding(b=list_of(OPEN, ["array", "null"])),
    "#/properties/e/properties/a": holding(
        e={
            "type": ["object", "null"],
            "additionalProperties": False,
            "properties": {"a": OPEN},
        }
    ),
}
FINE: dict[str, dict[str, Any]] = {
    "plain": OPEN,
    "nested": holding(a=holding(b=list_of(OPEN))),
    "prefix items": holding(a={"type": "array", "prefixItems": [OPEN]}),
    "pattern": {"type": "object", "patternProperties": {"^a": OPEN}},
    "union": holding(a={"anyOf": [OPEN, {"type": "null"}]}),
    "union beside a type": OPEN | {"allOf": [OPEN, CLOSED]},
    "definitions": holding(a={"$ref": "#/$defs/Line"}) | {"$defs": {"Line": OPEN}},
    "open on purpose": OPEN | {"additionalProperties": NULLABLE},
    "nullable but closed": holding(a=NULLABLE | {"additionalProperties": False}),
    "untyped but closed": holding(a=UNTYPED | {"additionalProperties": False}),
    "a field called properties": holding(properties={"type": "string"}),
    "a default is not a schema": holding(a={"type": "string", "default": UNTYPED}),
    "pydantic": Invoice.model_json_schema(),
}

asked: list[Action] = []


def answer(action: Action, prompt: Sequence[Part]) -> dict[str, Any]:
    asked.append(action)
    return {"lines": [], "largest": None}


@pytest.fixture
def fake_in_use(settings: Settings) -> None:
    settings.DEBUG = True
    settings.HYPERSCALE_AI_FAKE = "tests.test_schemas.answer"
    asked.clear()


def call(how: str, output: dict[str, Any]) -> object:
    if how == "run":
        return run(action(), instructions="", prompt="a", output=output)
    return asyncio.run(arun(action(), instructions="", prompt="a", output=output))


@both
@pytest.mark.parametrize("path", LEFT_OPEN)
@pytest.mark.usefixtures("fake_in_use")
def test_an_object_left_open_is_refused(how: str, path: str) -> None:
    with pytest.raises(ValueError, match="additionalProperties") as caught:
        call(how, LEFT_OPEN[path])

    assert f" {path} " in str(caught.value)
    assert asked == []


@both
@pytest.mark.parametrize("name", FINE)
@pytest.mark.usefixtures("fake_in_use")
def test_an_object_that_pydantic_ai_closes_is_not(how: str, name: str) -> None:
    call(how, FINE[name])

    assert asked == [action()]


# If one of these fails after an upgrade, pydantic-ai closes different objects now.


def sent(aws: FakeAWS, schema: dict[str, Any]) -> Any:
    request = Request("", ("a",), schema, 100, 30)
    asyncio.run(bedrock.send(choice(), request, stream=False))
    output = aws.sent["outputConfig"]["textFormat"]["structure"]["jsonSchema"]
    return json.loads(output["schema"])


@pytest.mark.parametrize("path", LEFT_OPEN)
def test_pydantic_ai_does_leave_it_open(aws: FakeAWS, path: str) -> None:
    node = sent(aws, LEFT_OPEN[path])

    for step in path.split("/")[1:]:
        step = step.replace("~1", "/")
        node = node[int(step) if isinstance(node, list) else step]

    assert node.get("additionalProperties") is not False


@pytest.mark.parametrize("name", FINE)
def test_pydantic_ai_does_close_them_all(aws: FakeAWS, name: str) -> None:
    objects: list[dict[str, Any]] = []

    def note(node: dict[str, Any]) -> dict[str, Any]:
        if "object" in (node.get("type") or ()):
            objects.append(node)
        return node

    json.loads(json.dumps(sent(aws, FINE[name])), object_hook=note)

    assert objects
    assert all(node["additionalProperties"] is False for node in objects)
