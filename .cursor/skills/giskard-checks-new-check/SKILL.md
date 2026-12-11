---
name: giskard-checks-new-check
description: Guides implementation of new or changed eval checks in the giskard-checks package—Check subclasses, discriminated kind registration, public exports, and tests. Use when adding or modifying built-in checks, LLM-based judges, @Check.register kinds, serialization of TestCase or Scenario, or when editing files under libs/giskard-checks/src/giskard/checks related to checks.
---

# giskard-checks — new check

## Scope

Library code lives under `libs/giskard-checks/`. Follow existing patterns; use absolute imports inside `giskard.checks`. Python 3.12+, Pydantic v2.

Read project rules when relevant: `libs/giskard-checks/.cursor/rules/02-project.mdc`, `03-development.mdc`.

## Classify the check

| Kind | Module | Base class |
|------|--------|------------|
| Deterministic (string, numeric, custom logic on trace) | `src/giskard/checks/builtin/` | `Check` (often shared helpers in existing builtins) |
| Uses LLM to score or classify | `src/giskard/checks/judges/` | `BaseLLMCheck` |

For one-off or experimental logic, users can use `from_fn` / `FnCheck` without a new class—only add a new type when it is a reusable, serializable primitive.

## Trace expression fields (`*_expr`)

### Naming and typing (required)

Fields that select data from the trace are named `*_expr` and typed `TraceExprStr`, `TraceExprStr | None`, or `TraceExprStr | MISSING` (import `MISSING` from `pydantic.experimental.missing_sentinel`). Otherwise `tests/core/test_trace_expr_enforcement.py` fails. Inside the library, import from `..core.extraction` / `..core.expressions`.

Do **not** add new `*_key` (JSONPath) fields: they are deprecated (removal not before 2.0) and exist only on legacy checks. New checks expose `*_expr` only.

### Expression syntax

- A sandboxed Jinja expression evaluated on the live `Trace`, e.g. `trace.last.outputs`, `trace.last.metadata.context`. Prefer `trace.last` over brittle indices; it is the usual default for "current turn" data.
- Plain data only: fields, computed fields and plain `@property` values. Nothing is callable; read sessions as `trace.sessions['x']`.
- Not a DoS boundary: never document expressions as safe for untrusted input.

### Reading values

- **`provided_or_resolve(trace, value=..., expr=..., default=self.default_x_expr)`** — direct value > `expr` > default expression (the `ClassVar`). Use it for every selectable input, subject included.
- Declare the default as `default_target_expr: ClassVar[str] = "trace.last.outputs"` and leave `target_expr` as `TraceExprStr | MISSING = MISSING`.

### Naming expression fields

- The field naming the **value under test** is always `target_expr` (matches the Giskard Hub).
- Every **other** expression field is `{static}_expr`, named after the sibling static field holding the literal it would otherwise resolve (`keyword`/`keyword_expr`, `context`/`context_expr`).

Optional inline-or-expression fields: type as `T | MISSING = MISSING` and `TraceExprStr | MISSING = MISSING`. Validate that exactly one source is set with a `@model_validator` where only one may be (see `StringMatching` / `ComparisonCheck`). Do not use `None` to mean "extract from trace": omit the field so it stays `MISSING`. Explicit `None` is only valid as a real value (e.g. `Equals(expected_value=None)`).

### Failures and types

- Unresolvable expressions become **`NoMatch`**. Check with `isinstance(x, NoMatch)` and return `CheckResult.error` with a message that names the field/key (structural — the assertion could not be evaluated). The same applies to wrong type for the configured mode, unsupported comparison, and similar preconditions.
- When the assertion runs and does not hold, return `CheckResult.failure`.
- Some paths return a **list** (multiple matches or list-valued expression). See `resolve` in `core/extraction.py` if the check must treat collections differently.

### Defaults

Use a `default_*_expr` `ClassVar` (e.g. `"trace.last.outputs"`) so typical scenarios need no extra configuration.

More detail: [reference.md](reference.md).

## Implementation checklist

1. **Kind string** — Pick a unique snake_case discriminator. Search the repo for `@Check.register("` to avoid duplicates.

2. **Class** — Subclass `Check[...]` or `BaseLLMCheck[...]` from `..core.check` / `..judges.base`. Use Pydantic `Field` for config. For non-LLM checks, implement `async def run(self, trace: TraceType) -> CheckResult` (use `CheckResult.success` / `CheckResult.failure` / `CheckResult.error`; put extra data in `details=` when useful).

3. **Registration** — Decorate with `@Check.register("your_kind")` on the class definition.

4. **Wire imports so the kind is registered** — Discriminated unions only know subclasses that were imported. Add an import of the new module to the appropriate package `__init__.py` (e.g. `builtin/__init__.py` re-exports; `judges/__init__.py` for judges). Update `src/giskard/checks/__init__.py` exports and `__all__` if the type is public API.

5. **Expression fields** — Follow the section above for every `*_expr`; run tests so `test_trace_expr_enforcement` passes.

6. **Tests** — Add `tests/builtin/test_<feature>.py` or extend an existing file (e.g. `test_judge.py`). Mirror package layout. Use `pytest` and async tests where `run` is async. Cover pass, fail, and edge cases (missing values, wrong types).

7. **Validate** — From the **repository root** (this monorepo uses the root `Makefile`):

   - `make test-unit PACKAGE=giskard-checks` — unit tests for that lib
   - `make check` — lint, format, compat, typecheck, etc.

   Use `make test PACKAGE=giskard-checks` if changes must coexist with functional tests.

   `make test-unit PACKAGE=giskard-checks` includes `tests/core/test_trace_expr_enforcement.py`.

## Serialization note

After `model_dump()`, `model_validate()` needs every custom `Check` subclass already imported. If deserialization tests fail with an unknown kind, ensure the defining module is imported on the test (or via package `__init__`) before validation.

## LLM checks

For `BaseLLMCheck`, implement `get_prompt` and respect `output_type` / structured parsing as in existing judges. Details: [reference.md](reference.md).
