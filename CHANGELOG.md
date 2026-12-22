# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.1] - 2026-12-22

### Fixed

- The source distribution uses the pax tar format, which PyPI will require. The
  code is the same as in 0.1.0.

## [0.1.0] - 2026-12-22

### Added

- `hyperscale.ai.Action`: one thing an app asks a model to do, by model class,
  budget tier and, optionally, a stricter residency and an effort.
- `hyperscale.ai.config.choose_model`: the model for an action, from a JSON
  document in an SSM parameter (or a local file in `DEBUG`). It is cached for 60
  seconds, and the last good value is kept when a refresh fails.
- `hyperscale.ai.run` and `hyperscale.ai.arun`: reserve credits, call Bedrock
  once, then settle or cancel. An answer the app can't use is still settled.
  `arun` streams, and cancelling it cancels the reservation. `metadata` may hold
  `int`, `str` and `UUID` values, and is checked before reserving.
- `hyperscale.ai.Image`, `Document` and `CachePoint`, for prompts that are more
  than text. Prompts over Bedrock's limits are refused before reserving.
- `hyperscale.ai.warm`: load boto3, pydantic-ai and the AWS credentials at
  start-up.
- `HYPERSCALE_AI_FAKE`: in `DEBUG`, a function of the app's own that answers
  calls when no model setting is configured. Credits are faked too.
- `ai_fake`: a pytest fixture that plays the model and the credit service. It
  fails a test that leaves a reservation open.
- Both fakes raise `ValueError` for an output schema that wouldn't work with a
  real model: one with an open object, or with keys that the model chooses.
- `manage.py ai_probe`: send each action's sample request to its real model,
  without using credits.
- The errors `AIError`, `InsufficientCredits`, `AIUnavailable` and
  `UnusableAnswer`.
- System checks `hyperscale_ai.E001` (an action wider than its app), `E002` (two
  actions with one name), `E003` (missing settings outside `DEBUG`), `E004`
  (an unknown app residency) and `E005` (an action with an unknown value).
