# Reference — check variants in giskard-checks

## Trace expression enforcement and helpers

- **Source**: `libs/giskard-checks/src/giskard/checks/core/extraction.py` and `core/expressions.py` — `TraceExprStr`, `provided_or_resolve`, `resolve_expr`, `NoMatch`.
- **Enforcement**: `libs/giskard-checks/tests/core/test_trace_expr_enforcement.py` — `*_expr` fields must carry the `TraceExprStr` marker (including inside unions with `None` or `MISSING`).
- **`MISSING` inline-or-expression** (`ComparisonCheck`): `expected_value: ExpectedType | MISSING = MISSING` and `expected_value_expr: TraceExprStr | MISSING = MISSING`; validate with `is MISSING` checks; in `run`, call `provided_or_resolve(trace, value=self.expected_value, expr=self.expected_value_expr)` so an inline `expected_value` (including explicit `None`) skips the expression.
- **Multi-match**: list-ness is decided by the resolved value's type; lists, tuples and sets are kept, generators are materialized.
- **Legacy `*_key`**: JSONPath fields are deprecated; do not add new ones.

## Non-LLM `Check`

- See `libs/giskard-checks/src/giskard/checks/builtin/` for patterns: comparison checks, `FnCheck`, `StringMatching` / `RegexMatching`, `SemanticSimilarity`.
- Subclass `Check[InputType, OutputType, TraceType]` when generics matter; many builtins use `Trace[dict[str, str], dict[str, str]]` or similar.
- Prefer returning `CheckResult` with clear `message` and structured `details` for debugging.

## `BaseLLMCheck` (judges)

- Defined in `libs/giskard-checks/src/giskard/checks/judges/base.py`.
- Implement `get_prompt()` returning `str`, `Message`, `MessageTemplate`, or `TemplateReference`.
- Default structured output model is `LLMCheckResult` (`passed`, `reason`); override `output_type` if using a different Pydantic model for the LLM response.
- Uses `WithGeneratorMixin` — generator defaults come from library settings (`set_default_generator` / `get_default_generator` in public API).
- Examples: `Groundedness`, `Conformity`, `LLMJudge` in the same `judges/` package.

## Export surfaces

Typical touch points for a **public** check:

1. `builtin/__init__.py` or `judges/__init__.py` — import and re-export; update `__all__`.
2. `src/giskard/checks/__init__.py` — import from submodule and add to `__all__` alongside other checks.

Internal-only types are rare; if you add one, skip top-level exports but still register the kind and import the module where deserialization must work.
