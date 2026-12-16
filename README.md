# hyperscale-ai

AI calls for Django apps on Amazon Bedrock. An app says what it needs: a class
of model, a budget, and where its data may be processed. One central setting
says which model that is, so you can change models without releasing every app.

Each call reserves credits from a credit service, makes one request to the
model, then settles or cancels the reservation. Your app never imports boto3 or
pydantic-ai, or calls the credit service itself.

It needs Python 3.14 and Django 6.1.

## Install

```sh
uv add hyperscale-ai
```

```python
INSTALLED_APPS = [
    # ...
    "hyperscale.ai",
]
```

## Settings

| Setting | What it is |
|---|---|
| `HYPERSCALE_AI_PARAMETER` | The name of the SSM parameter that holds the model setting. |
| `HYPERSCALE_AI_RESIDENCY` | Where the app's data may be processed: `global`, `eu` or `uk`. |
| `CREDIT_SERVICE_BASE_URL` | The address of the credit service. |
| `CREDIT_SERVICE_API_KEY` | The app's key for it. |
| `HYPERSCALE_AI_PROBES` | The module that holds your sample requests. Only [`ai_probe`](#try-the-real-models) reads it. |
| `HYPERSCALE_AI_CONFIG_FILE` | A local file to use instead of the parameter. Ignored unless `DEBUG` is on. |
| `HYPERSCALE_AI_FAKE` | A function that answers calls [in development](#in-development). Ignored unless `DEBUG` is on. |

The first four are required when `DEBUG` is off. Django's system checks fail if
one is missing, or if an action is misspelt or allows a wider residency than its
app.

### The model setting

The parameter is a plain `String` that holds JSON. It names a model for every
class in every residency:

```json
{
  "version": 1,
  "models": {
    "economy": {
      "global": {"model": "bedrock:global.anthropic.claude-haiku-5-5"},
      "eu": {"model": "bedrock:eu.anthropic.claude-haiku-5-5"},
      "uk": {"model": "bedrock:anthropic.claude-haiku-5-5"}
    },
    "balanced": {
      "global": {
        "model": "bedrock:global.anthropic.claude-sonnet-5-5",
        "settings": {"thinking": "low", "cache": true}
      },
      "eu": {"model": "bedrock:eu.anthropic.claude-sonnet-5-5"},
      "uk": {"model": "bedrock:anthropic.claude-sonnet-5-5"}
    },
    "flagship": {
      "global": {"model": "bedrock:global.anthropic.claude-opus-5-5"},
      "eu": {"model": "bedrock:eu.anthropic.claude-opus-5-5"},
      "uk": {"model": "bedrock:anthropic.claude-opus-5-5"}
    }
  }
}
```

The model names are examples. Check which models your AWS account can use on
each route. `settings` is optional: `thinking` is `low`, `medium` or `high`, and
`cache` turns on the cache points that an app puts in its prompts.

Each process keeps the setting for 60 seconds. If it can't be read, or any part
is wrong, the process logs `ai.setting_refresh_failed` and keeps the last good
one.

### Residency

| Value | Where a request may be processed | Model ID |
|---|---|---|
| `global` | any AWS region | starts with `global.` |
| `eu` | AWS regions on the EU route | starts with `eu.` |
| `uk` | London only | no prefix |

Every request goes to Bedrock in London (`eu-west-2`), which sends it on if the
route allows. A model ID on the wrong route is refused. An action can be
stricter than its app, but never wider.

### AWS permissions

The app's role needs:

- `ssm:GetParameter` on the parameter
- `bedrock:InvokeModel`, for `run`
- `bedrock:InvokeModelWithResponseStream`, for `arun`

Allow the two Bedrock actions only on the inference profiles and models for the
app's residency. The AWS account also needs access to each model.

## Make a call

Define each action once, at module level:

```python
from django.contrib.auth.decorators import login_required
from django.http import HttpRequest, HttpResponse
from django.shortcuts import render
from pydantic import BaseModel

from hyperscale import ai

DRAFT_REPLY = ai.Action("draft_reply", model_class="balanced", budget_tier="small")


class Reply(BaseModel):
    subject: str
    body: str


@login_required
def draft_reply(request: HttpRequest) -> HttpResponse:
    message = request.POST.get("message", "")
    if not message.strip():  # or `run` would raise ValueError
        return render(request, "write_something.html", status=400)
    try:
        reply = ai.run(
            DRAFT_REPLY,
            instructions="Draft a short, friendly reply to this customer.",
            prompt=message,
            output=Reply,
            metadata={"user_id": request.user.pk},
        )
    except ai.InsufficientCredits:
        return render(request, "no_credits.html", status=402)
    except ai.AIError:
        return render(request, "try_again.html", status=503)
    return render(request, "reply.html", {"reply": reply})
```

- `model_class` is `economy`, `balanced` or `flagship`.
- `budget_tier` sets the longest answer, in tokens: `tiny` (1,000), `small`
  (4,000), `standard` (8,000) or `large` (32,000).
- `residency` and `effort` (`low`, `medium` or `high`) are optional. They
  override the app's residency and the central setting's `thinking`.
- `output` is a pydantic model, or a JSON schema if you want a dict.
- `parse` is optional. It turns the answer into your result, and refuses one
  with `ValueError`, or with `UnusableAnswer("your_code")`.
- `metadata` goes to the credit service with the reservation. Its keys are
  strings, and its values are `int`, `str` or `UUID` (sent as a string). Use IDs
  only. Anything else raises `ValueError`. That includes `None`, which is the
  `pk` of a user who isn't logged in.
- `timeout` is in seconds. The default is 30 and the most is 540.

Check an answer as you would a user's input. Limits such as `minimum` and
`maxItems` reach the model only as hints.

Some schemas don't work with the real models:

- **Keys that the model chooses**, as in a `dict[str, int]` field. They never
  come back, and you pay for the answer. Use a list of objects instead.
- **Open objects.** Bedrock wants `"additionalProperties": false` on every
  object. The library adds it for you where `type` is exactly `"object"`. Add it
  yourself to an object with no `type`, or with a list such as
  `["object", "null"]`. Do the same for every object inside one of those, or
  inside an array like it: for example, a plain object in the `items` of a
  `["array", "null"]`.
- **Large or recursive schemas.** Claude refuses a schema that is recursive, or
  that has more than 24 optional fields or 16 fields of mixed types.

In development and in tests, the first two raise `ValueError`. Only
[`ai_probe`](#try-the-real-models) finds the third.

### In async code and background jobs

`arun` takes the same arguments. It streams, so a long answer doesn't lose its
connection. This one reads a PDF:

```python
from typing import Any

from hyperscale import ai

SUMMARISE = ai.Action("summarise_contract", model_class="flagship", budget_tier="large")
SCHEMA = {
    "type": "object",
    "properties": {"points": {"type": "array", "items": {"type": "string"}}},
    "required": ["points"],
}


def points(answer: dict[str, Any]) -> list[str]:
    if not answer["points"]:
        raise ai.UnusableAnswer("no_points")
    return answer["points"]


async def summarise(contract_id: int, pdf: bytes) -> list[str]:
    return await ai.arun(
        SUMMARISE,
        instructions="List the main points of this contract.",
        prompt=[ai.Document(pdf, "application/pdf"), ai.CachePoint(), "Be brief."],
        output=SCHEMA,
        parse=points,
        metadata={"object_id": contract_id},
        timeout=300,
    )
```

`parse` runs in a thread, so it may use the ORM. If you cancel `arun` before the
model has answered, the reservation is cancelled too.

`CachePoint()` caches everything before it, where the central setting allows it.

### Errors

Every error is an `AIError`, with a short code in `reason`.

| Error | Meaning | Charged |
|---|---|---|
| `InsufficientCredits` | the reservation was refused (402) | no |
| `AIUnavailable` | no setting, credit service fault, or the model refused, timed out or was throttled | no |
| `UnusableAnswer` | the model answered, but it was cut off, refused or didn't parse | yes |

Nothing is retried. A prompt, `metadata` or timeout that can't be used raises
`ValueError` before any credits are reserved.

### Images and documents

| | Types | Most in a call | Largest |
|---|---|---|---|
| `Image` | JPEG, PNG, GIF, WebP | 20 | 3.75 MB |
| `Document` | PDF | 5 | 4.5 MB |

All the files in a call can come to about 15 MB. A document needs some text
beside it.

Bedrock also refuses an image over 8,000 pixels wide or high. The library
doesn't check that, so scale large photos down first. We haven't confirmed that
the model sees the pictures in a PDF as well as its text, so send a scan as
images.

## Call `warm()` at start-up

The first call loads boto3, pydantic-ai and the AWS credentials, which takes
seconds and comes out of its timeout. Load them at start-up instead, in
`wsgi.py` or `asgi.py`:

```python
from django.core.wsgi import get_wsgi_application

from hyperscale import ai

application = get_wsgi_application()
ai.warm()
```

If your server forks its workers, `warm()` must finish before the fork or run
after it. Don't run it in a background thread.

## In development

With `DEBUG` on, calls can go to a function of yours. Credits are faked too, and
no other setting is needed.

```python
# settings.py
HYPERSCALE_AI_FAKE = "myapp.fakes.answer"
```

```python
# myapp/fakes.py
from collections.abc import Sequence
from typing import Any

from hyperscale.ai import Action


def answer(action: Action, prompt: Sequence[Any]) -> dict[str, Any]:
    if action.name == "draft_reply":
        return {"subject": "Your order", "body": "It's on its way."}
    return {"points": ["A sample point."]}
```

It may raise `AIUnavailable`. Prompts, actions and answers are checked as they
are for a real call, and no request is sent.

To call real models from your own machine, set `HYPERSCALE_AI_CONFIG_FILE` to a
copy of the model setting, and the residency and credit settings too. It uses
your own AWS profile. The fake is then off.

## In tests

The `ai_fake` pytest fixture comes with the library. It plays the model and the
credit service, with `DEBUG` on or off, and needs no settings:

```python
from hyperscale.ai import UnusableAnswer


def test_drafts_a_reply(admin_client, ai_fake):
    ai_fake.answer = {"subject": "Hello", "body": "Thanks for writing."}

    response = admin_client.post("/reply/", {"message": "Where is my order?"})

    assert b"Thanks for writing." in response.content
    [call] = ai_fake.calls
    assert call.prompt == ("Where is my order?",)
    assert ai_fake.reservations[0].outcome == "settled"


def test_says_when_there_is_no_usable_answer(admin_client, ai_fake):
    ai_fake.fail_with = UnusableAnswer("cut_off")

    response = admin_client.post("/reply/", {"message": "Where is my order?"})

    assert response.status_code == 503
```

- `answer`: a dict, or a function like the development one. The function can't
  use the database.
- `fail_with`: an `AIError` for every call to end in.
- `credits_exhausted`: set it to `True` to have reservations refused.
- `calls`: what reached the model. Each has `action`, `instructions`, `prompt`
  (always a tuple), `output` and `metadata` (as it would be sent).
- `reservations`: each has `model_key`, `tier` and `outcome`, which is `open`,
  `settled` or `cancelled`.

The fixture fails the test if a reservation is left open. It also fails it if
`answer` isn't a dict that JSON can hold, or if it lacks a field that a dict
schema requires at its top level. It checks nothing else against a dict schema.
A pydantic model checks the answer itself, as for real.

The fixture never reads the model setting, even if one is configured, so every
`model_key` is a placeholder such as `bedrock:global.anthropic.fake-balanced`. It
does use the app's residency, if that's set.

## Try the real models

The fakes can't tell you whether a model accepts your schema, or whether your
role may call it. `ai_probe` can. Give it one sample request for each action,
with made-up data:

```python
# myapp/model_probes.py
from myapp.views import Reply

PROBES = {
    "draft_reply": lambda: {
        "instructions": "Draft a short, friendly reply to this customer.",
        "prompt": "Where is my order?",
        "output": Reply,
    },
}
```

```python
# settings.py
HYPERSCALE_AI_PROBES = "myapp.model_probes"
```

```console
$ python manage.py ai_probe
OK draft_reply
FAIL summarise_contract AccessDeniedException
```

Run it as the app's own role, with its real settings, to test its permissions
too. It uses no credits, but AWS charges for the requests. It exits with 1 if a
probe fails or an action has none (`NO PROBE`).

The command imports only your URLconf and your probes module. If an action is
defined anywhere else, such as in a background job, it isn't found and nothing
warns you. So import those modules in your probes module.

- `--action NAME` tries one action.
- `--stream` streams, as `arun` does. That needs its own AWS permission.
- `--timeout SECONDS` replaces each probe's own timeout.

## Logs

The library never logs a prompt, an answer, a file name or an API key. Its log
lines hold IDs, codes, the model, the residency and token counts. When a call
fails they also hold the AWS request ID and the start of AWS's error message.

| Message | Level | When |
|---|---|---|
| `ai.call_settled` | INFO | the model answered |
| `ai.call_failed` | WARNING | the model didn't answer |
| `ai.reserve_failed` | ERROR | the credit service failed |
| `ai.settle_failed` | ERROR | the app got its answer, but the settle failed, so the customer may not have been charged: check the reservation. The record has the token counts |
| `ai.cancel_failed` | WARNING | the reservation will expire by itself |
| `ai.setting_refresh_failed` | ERROR | the model setting couldn't be read |
| `ai.fake_failed` | ERROR | your development fake raised an error, or didn't return a dict |

The details are in each record's extra fields, so use a formatter that shows
them.

At `DEBUG`, botocore logs every request and answer in full. So the first call
raises the `botocore` loggers to `INFO`, for your whole app.

If `ai.call_failed` has the `error_code` `unsupported_model`, this version of
pydantic-ai doesn't know the model, or knows that it can't return structured
answers. Upgrading `pydantic-ai-slim` may fix it. Otherwise choose another
model.
