# Select values from a live read-only view of the Trace, not a dump or an expression language

Status: accepted (2026-12-11)

Checks select values from a `Trace` with `jsonpath-ng` strings (`*_key`). Each lookup runs `Trace.model_dump()` first, so derived values had to be `computed_field`s (e.g. `Trace.last`), which duplicates data in every dump. The draft `*_expr` work (#3045) proposed a sandboxed Jinja expression instead.

We keep `*_key` and `jsonpath-ng` and run the path over a lazy, read-only **live view** of the `Trace`, not over a dump. The view implements only what `jsonpath-ng` calls on a dict (`.get`, `[]`, `.keys()`, `len`) and wraps children on access. Matched subtrees are dumped to plain data, so returned values keep today's shape.

- **Visible:** public fields and public `@property` values, including those on custom `Trace` subclasses. A visible property runs on access, so it must be cheap and free of side effects (documented on `Trace`). A visible property that raises (`AttributeError` included) is skipped during enumeration (wildcard, `..`, `values()`, `items()`, iteration) and raises on direct access, so one raising property cannot break unrelated selectors.
- **Hidden:** attribute names on pydantic models starting with `_` (`_private`, `__class__`, `__dict__`), pydantic API names (`model_dump`, `model_config`), and arbitrary non-pydantic objects reached through `metadata`. The underscore rule applies to model attribute names only; mapping keys (`metadata`, dict outputs) are plain data, all visible, matching the old dump-based behaviour.
- **Parser:** today's core `jsonpath-ng` parser, with parsed paths cached (parsing, ~4 ms, costs far more than the dump, ~0.2 ms). No new syntax.
- **`Trace.last`:** stops being a `computed_field` and becomes a plain `@property`. It was a workaround to make JSONPath see it. Existing paths such as `trace.last.outputs` keep working. Dumps no longer contain `last`; older dumps that do still load (`Trace` ignores extra keys).
- **`*_key` is not deprecated.** The draft `*_expr` fields and the Jinja engine are dropped; #3045 is superseded.

## Security guarantee

No code execution, and no reach outside public `Trace` data. Not guaranteed: denial of service. Path depth and result size scale with the trace, and a future filter parser would add regex. The docs say so.

## Considered options

- **Sandboxed Jinja `*_expr` (#3045):** most expressive, but its caps are "not a DoS boundary", filters bypass them (100 MB strings in ~1 s observed), every public attribute on objects in `metadata` is readable, and Jinja's sandbox has a history of escapes (all fixed as of 3.1.6). Adds seven fields across about 12 checks and a wire-compat break for older versions.
- **Restricted-language libraries (JMESPath, CEL, JSONata, Rego):** none reads live objects; they need a dump or `computed_field` again.
- **`glom`:** reads live objects but has no underscore filtering and no string filters.
- **`jsonpath_ng.ext` (filters):** works on the view, but adds regex and arithmetic operators. Deferred.

## Consequences

- We own a small security-critical module (the view); it needs tests for hidden names and for parity with the dump-based `resolve()`.
- Selecting a whole nested trace (e.g. a `sessions` subtree or `trace.*`) now returns a dump without `last`, where the old dump-based code included it. Accepted consequence of making `last` a plain property.
- No computation inside a selector (joins, defaults, arithmetic).
- Filters and `*` beyond core JSONPath are a later, separate decision.

Research and prototype: `.scratch/selector-mechanism/` (`research/`, `prototype/PROTOTYPE_live_view.py`).
