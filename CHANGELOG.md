# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `hyperscale.ai.Action`: one thing an app asks a model to do, by model class,
  budget tier and, optionally, a stricter residency and an effort.
- `hyperscale.ai.config.choose_model`: the model for an action, from a JSON
  document in an SSM parameter (or a local file in `DEBUG`). It is cached for 60
  seconds, and the last good value is kept when a refresh fails.
- The errors `AIError`, `InsufficientCredits`, `AIUnavailable` and
  `UnusableAnswer`.
- System checks `hyperscale_ai.E001` (an action wider than its app), `E002` (two
  actions with one name), `E003` (missing settings outside `DEBUG`), `E004`
  (an unknown app residency) and `E005` (an action with an unknown value).
