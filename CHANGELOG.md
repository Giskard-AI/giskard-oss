# Changelog

All notable user-facing changes are documented in this file.

Giskard v3 is a new, incompatible generation of the project. It is a
rewrite for testing, evaluating, and red-teaming AI agents. It is not an
in-place upgrade of the v2 API.

## [3.0.0] - Unreleased

### Breaking changes

- **Python 3.12 or newer is required.** Python 3.9, 3.10, and 3.11 are no
  longer supported.
- **The v2 monolith and its ML-model workflow are not part of v3.** This
  includes `giskard.Model`, `giskard.Dataset`, the automatic tabular/ML scan,
  the `giskard.testing` ML test suite, and Giskard Hub integration. Keep using
  `giskard[llm]>2,<3` for these v2-only features.
- **v2 LLM Scan and RAGET have new APIs.** Use
  `giskard.scan.vulnerability_scan` for agent vulnerability scanning, and
  `giskard.scan.quality_scan` with a knowledge base for RAG-quality
  evaluation. Existing v2 scan reports, test sets, and scripts need migration.
- **Imports now use focused packages.** The primary testing and scanning APIs
  live under `giskard.checks` and `giskard.scan`. `giskard.agents`,
  `giskard.llm`, and `giskard.core` remain focused public packages for agent
  workflows, LLM routing, and shared utilities.

### Added

- `Scenario.errored(reason)` and `Scenario.skipped(reason)` declare a scenario
  that is reported without being run, and `giskard.checks.is_recordable_error`
  tells a refusal or temporary model failure from an error that would repeat.
- `giskard.agents.UnusableAnswerError`, a `WorkflowError` raised when the model's
  answer is empty or can't be parsed. `ChatWorkflow.steps()` raises it instead of
  the underlying pydantic `ValidationError`, which is on `.exception`.
- `giskard.checks.RecordableInputError`, which a custom `InteractionSpec` raises
  to record an input generation failure instead of aborting the run. An `Interact`
  input generator's recordable errors are chained under it when a trace is built
  outside `Scenario.run`.
- `Suite.run` and `Scenario.run` now record a temporary or unusable-answer
  failure of an input generator (rate limit, 5xx, timeout, invalid answer, and
  on the any-llm backend a dropped connection) as an errored scenario instead of
  raising, even with `return_exception=False`. Target and check errors are
  unchanged.
- `giskard.agents.is_transient_error`. The any-llm generator now retries
  with it, so a `ProviderError` with a 4xx status other than 408 or 429 is no
  longer retried, and it raises `UnusableAnswerError` for a truncated answer.
- A modular Python workspace with five public libraries:
  `giskard-core`, `giskard-llm`, `giskard-agents`, `giskard-checks`, and
  `giskard-scan`.
- `giskard-checks`: an async-first API for building `Scenario` objects from
  interactions and checks, then running them in `Suite` objects. It supports
  synchronous and asynchronous targets, multi-turn traces, parallel scenario
  execution, JUnit export, and LLM-as-judge checks.
- Built-in checks for comparisons, text and regex matching, JSON validity,
  semantic similarity, readability, Rego policies, composition, and custom
  functions.
- `giskard-scan`: native red teaming and quality evaluation for AI agents.
  `vulnerability_scan` covers prompt injection, jailbreaks, harmful content,
  stereotypes, misinformation, and related threats. `quality_scan` evaluates
  knowledge-base and RAG behavior.
- Scan generators for adversarial prompts, indirect prompt injection,
  Crescendo, GOAT, GCG, HarmBench, refusal, sycophancy, and knowledge-base
  quality scenarios.
- Experimental third-party scanner support through `third_party_scan`, with
  optional `garak` and `deepteam` integrations.
- Provider-agnostic LLM routing plus optional OpenAI, Google, Anthropic,
  Azure, and LiteLLM integrations.
- Optional, aggregated telemetry. Prompts, outputs, and scenario text are not
  sent. Set `DO_NOT_TRACK=1` or `GISKARD_TELEMETRY_DISABLED=1` before import to
  opt out.
- `giskard.checks.set_default_generator` accepts a model identifier string
  (e.g. `"openai/gpt-4o-mini"`) in addition to a `BaseGenerator` instance.
- `giskard-agents` (1.0.7): `validate_template` checks an inline message template
  against allowed and required variables.

### Changed

- **Pass rate now excludes errored scenarios.** `SuiteResult.pass_rate` is
  `passed / (passed + failed)`, matching the Giskard Hub. It was
  `passed / total`, so errored scenarios used to lower it. It is `None` when
  no scenario passed or failed. CI gates such as `pass_rate >= x` become
  more lenient when scenarios error, and `pass_rate` is `None` (so
  `pass_rate >= x` raises `TypeError`) when every scenario errors. Gate on
  `result.errored_count == 0 and (result.pass_rate or 0) >= x`. See
  [GLOSSARY.md](GLOSSARY.md).
- **New suite report.** `SuiteResult.print_report()` prints a header, one line
  per scenario, `Passed` / `Failures` / `Errors` sections and a summary with a stacked
  status bar (passed, failed, errored, skipped) and the pass rate. Token
  usage, LLM turns, tool calls and per-check metric lines are no longer shown.
- **Single results use the same layout.** `ScenarioResult`, `TestCaseResult`
  and `CheckResult` print like their entry in the suite report, and a single
  result also names its passing checks. The banner rules and step count are
  gone. JUnit `system-out` changes with it.
- **`print_report(show_traces=...)`** selects which scenarios get their trace
  in the end section: `"none"`, `"failed"` (default) or `"all"`.
- **`Suite.run(show_traces=...)` takes the same values.** `verbose=False`
  prints nothing and ignores `show_traces`; `show_traces` is
  `'none' | 'failed' | 'all'`, default `'failed'`. The single progress bar is
  replaced by one line per scenario as it finishes, plus a live footer in a
  terminal.
- **Traces render as numbered interactions** with labelled `in` / `out` lines. Strings
  are plain wrapped text with real newlines, and values are never truncated.
  A custom `Trace` subclass keeps its own rendering.
- `giskard-core` (1.0.4) imports `posthog` only when telemetry is enabled.
- `giskard-agents` (1.0.7) loads its exports lazily, so `giskard.agents.templates`
  imports on its own.

### Fixed

- `giskard-scan[deepteam]` installs `sentry-sdk`, which `deepteam` imports at
  module level but does not declare. Without it, `import deepteam` fails after
  a fresh extra install (release unit tests on this extra failed the same way).
- `SemanticSimilarity` returns ERROR for collection-valued answers or
  references, so `Not` preserves the error instead of passing without
  computing similarity.
- `Interact.generate()` now uses the live `inputs`/`outputs` fields after
  `model_copy(update=...)`. GCG scans previously sent the unsuffixed HarmBench
  prompt because the copied Interact kept a stale input provider.
- A multi-index JSONPath such as `trace.last.outputs[0,1]` always resolves to a
  list, like `*` and `..` already did. It previously returned a bare scalar when
  only one of the indices existed, so `match="any"/"all"/"none"` errored on the
  shorter inputs of the same run. A check without `match` on such a path now
  compares against a one-item list instead of a scalar, and a path where no
  index exists resolves to `[]` instead of no match.

### Installation

```sh
pip install giskard
pip install "giskard[scan]"
pip install "giskard[openai]"
```

The base `giskard` package installs checks. Add `scan` for automatic
vulnerability and quality scans, and add the provider extra needed by your
LLM-backed checks or generators.

### Migration guide

1. Move agent tests to `giskard.checks`. Wrap the system under test as a
   synchronous or asynchronous callable, then model each evaluation as a
   `Scenario` made of interactions and checks.

2. Replace v2 LLM Scan calls with `vulnerability_scan`. Describe the target
   agent and choose the threat coverage, language, concurrency, and target
   mode needed by your application.

3. Replace RAGET test-set generation and evaluation with `quality_scan` and a
   `KnowledgeBase`. Review the new scenario-based result model before porting
   any thresholds or report processing.

4. If your project uses tabular/ML automatic scanning, Hub, or the legacy ML
   test suite, keep that part on v2. Those features are deliberately outside
   the v3 product scope.

5. Rebuild test suites and report processing around the new scenario and suite
   result models. Then re-run your test suite.

### Notes

- This changelog is intentionally migration-focused. It covers the release
  boundary from `v2.19.2` to the v3 codebase, rather than reproducing every
  commit from the rewrite.

[3.0.0]: https://github.com/Giskard-AI/giskard-oss/compare/v2.19.2...main
