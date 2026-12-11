---
labels: [ready-for-agent]
status: open
---
# Spec: Live read-only view for Trace selectors

Decision record: `docs/adr/0001-live-view-for-trace-selectors.md`. Map and research: `.scratch/selector-mechanism/`.

## Problem Statement

Check authors select values from a `Trace` with JSONPath `*_key` strings. Every lookup runs `Trace.model_dump()` first, so a derived value such as `trace.last` has to be declared as a `computed_field`, which duplicates data in every dump. Authors cannot add a derived value to a custom `Trace` without bloating its serialized form. The alternative proposed in draft PR #3045 (sandboxed Jinja `*_expr`) adds seven fields across about 12 checks, breaks older readers, and cannot be made safe against denial of service. Selector strings may be written by untrusted parties (Hub users, LLMs), so whatever replaces the dump must not execute code or expose anything beyond public `Trace` data.

## Solution

Keep `*_key` and today's `jsonpath-ng` syntax. Run the path over a lazy, read-only live view of the `Trace` instead of a dump. Public fields and public `@property` values are selectable, including on custom `Trace` subclasses. Underscore-prefixed model attribute names (not mapping keys), pydantic API names and arbitrary non-pydantic objects are not. `Trace.last` becomes a plain `@property`. Returned values keep today's plain-data shape, and existing paths keep working unchanged. Parsed paths are cached.

## User Stories

1. As a check author, I want `trace.last.outputs` to keep working unchanged, so that my existing checks do not break.
2. As a check author, I want every existing `*_key` path to return the same value as before, so that upgrading is safe.
3. As a check author, I want to add a derived value to my custom `Trace` as a plain `@property`, so that I can select it without a `computed_field`.
4. As a check author, I want derived values to stay out of `model_dump()`, so that saved traces are not bloated with duplicated data.
5. As a check author, I want wildcard, slice, union and descendant paths to behave as today, so that list-valued selectors keep returning lists.
6. As a check author, I want a missing path to return `NoMatch` as today, so that my missing-value handling still works.
7. As a check author, I want selected objects to come back as plain data (dicts, lists, scalars), so that downstream code, judges and Rego see the same shapes as today.
8. As a check author, I want selectors on session traces (`trace.sessions...`) to keep working, so that multi-session scenarios are unaffected.
9. As a Hub operator, I want a selector string supplied by an end user to be unable to execute code, so that accepting it is safe.
10. As a Hub operator, I want `_private`, `__class__`, `__dict__` and similar names to return no match when they are model attributes, so that a selector cannot reach Python internals (underscore keys of plain dicts such as `metadata` stay selectable).
11. As a Hub operator, I want pydantic API names (`model_dump`, `model_config`, etc.) to return no match, so that a selector cannot reach model machinery.
12. As a Hub operator, I want arbitrary non-pydantic objects stored in `metadata` to be unreachable by path, so that a selector cannot read secrets such as an `api_key` attribute.
13. As a security reviewer, I want the guarantee stated precisely (no code execution, no reach outside public `Trace` data; DoS not guaranteed), so that I do not over-trust it.
14. As a library maintainer, I want parsed paths cached, so that repeated lookups do not pay the ~4 ms parse cost each time.
15. As a library maintainer, I want the view to implement only what `jsonpath-ng` calls on a dict, so that the security-critical surface stays small.
16. As a library maintainer, I want a parity test against the old dump-based `resolve()` over every check's default key and the session traces, so that regressions are caught.
17. As a library maintainer, I want a hidden-names test, so that the safety boundary is enforced by CI.
18. As a check author with a stored dump that contains `last`, I want it to still load, so that older saved traces keep working.
19. As an author of a custom `Trace` property, I want documentation that properties run on access and must be cheap and side-effect free, so that I do not write a slow or mutating property.
20. As a user running checks on trusted content, I want no new syntax or fields to learn, so that nothing changes in my workflow.
21. As a maintainer, I want `*_key` not deprecated and no `*_expr` fields added, so that the public check API stays small and wire-compatible with older versions.

## Implementation Decisions

- **View module.** A new internal module provides a lazy read-only view over `Trace` and nested pydantic models, mappings and sequences. It implements only the dict operations `jsonpath-ng` uses (`.get`, `[]`, `.keys()`, `len`) and wraps children on access. A ~100-line prototype exists (`.scratch/selector-mechanism/prototype/PROTOTYPE_live_view.py`); it is a starting point and a reference, not shipped code.
- **Visibility rules.** Visible: public pydantic fields, public computed fields, and public `@property` / `cached_property` values defined by user classes (including custom `Trace` subclasses). Hidden: model attribute names starting with `_` (the rule applies to attribute names on pydantic models, not mapping keys; all dict keys, including underscore-prefixed ones, stay visible), pydantic API names, and anything on arbitrary non-pydantic objects (including objects inside `metadata`), which are not walked at all. A visible property that raises is skipped during enumeration (wildcard `*`, descendants `..`, `values()`, `items()`, iteration) (an `AttributeError` included) and raises on direct access (e.g. `trace.boom`; a direct `AttributeError` is a no-match as before).
- **Sequences.** Sequence views are real `list` subclasses so `jsonpath-ng` index/slice/wildcard operations work.
- **Result shape.** Matched subtrees are dumped to plain data before return, so returned values keep today's types. This is why `to_json_like()` from #3045 is not needed.
- **`resolve(trace, key)`.** Runs the cached parsed path over the view of the trace, keeping the existing `{"trace": ...}` root. Parsed paths are cached (bounded cache keyed by the key string). Uses the core `jsonpath-ng` parser only; no `jsonpath_ng.ext`, so no filters, regex or arithmetic.
- **List-ness.** Unchanged: decided by the path's syntax (`_is_list_expression`) or by more than one match. No return-type rule.
- **Errors and missing values.** Unchanged from today, except that a raising visible property is skipped while enumerating and raises on direct access (`NoMatch` for no match; invalid syntax rejected at validation). Confirm against current behaviour while implementing; do not change it.
- **`Trace.last`.** Stops being a `computed_field` and becomes a plain `@property`. Dumps no longer contain `last`. Older dumps that contain `last` must still load (`Trace` ignores that extra key on input).
- **Docs.** `Trace` documents that visible properties run on access and must be cheap and side-effect free. The selector docs state the security guarantee: no code execution and no reach outside public `Trace` data; denial of service is not guaranteed because path depth and result size scale with the trace.
- **Unchanged.** `*_key` fields, their defaults, names and serialization are untouched. No `*_expr` fields, no Jinja engine, no deprecation warning, no scaffolding-skill or README rewrite.

## Testing Decisions

- **Good tests** assert external behaviour only: given a `Trace` and a key string, what `resolve` returns. They do not import or assert on the view class.
- **Primary seam: `resolve(trace, key)`** in the core extraction module. Existing prior art: the extraction tests in `tests/core/test_extraction.py`; also `test_target_key.py`, `test_key_naming_convention.py`, `test_jsonpath_enforcement.py` as regression coverage.
- **Parity test (required).** Freeze the old dump-based behaviour as the reference inside the test, then assert equal results for every check's default key and the existing session traces, plus the list-ness cases (wildcard, slice, union, descendant, multi-match, single match, no match).
- **Hidden-names tests (required).** `_private`, `__class__`, `__dict__`, `model_dump`, `model_config` and a non-pydantic object inside `metadata` (with a secret-like attribute) all resolve to `NoMatch`.
- **Derived-value tests.** A custom `Trace` subclass with a public `@property` is selectable; a property starting with `_` is not.
- **Secondary seam: `Trace`.** `model_dump()` has no `last`; a dump containing `last` still loads; `trace.last` still returns the last interaction or `None`.
- Parse-cache behaviour is verified indirectly (repeated `resolve` returns identical results); no test asserts on cache internals.

## Out of Scope

- Filters (`[?...]`) via `jsonpath_ng.ext`: deferred to its own effort because it adds regex and arithmetic operators.
- Any DoS guarantee (depth, result size, regex).
- Landing or reworking PR #3045; carrying forward `to_json_like()`, serializable judge `details`, judge-template list joining, return-type list-ness, or the scaffolding skill and README edits (all dropped).
- Hardening Jinja templates in `giskard-agents`.
- Deprecating `*_key` or adding computation (joins, defaults, arithmetic) inside selectors.

## Further Notes

- Cost evidence from the prototype: `parse()` ~4.1 ms per lookup dominates; `model_dump()`+find ~0.18 ms; live view ~0.04 ms on a 300-interaction, 6 MB trace. Caching parsed paths matters more than removing the dump.
- The view is a small security-critical module; keep it minimal and review it as such.
- Not yet checked in the prototype: that every existing `*_key` path in the repo parses identically under the core parser; the parity test covers this.
