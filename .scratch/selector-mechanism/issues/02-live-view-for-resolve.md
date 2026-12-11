# 02: Live view for `resolve`, with parity and hidden-name tests

**What to build:** `resolve` walks a lazy read-only view of the `Trace` instead of a `model_dump()`, using the core `jsonpath-ng` parser with no new syntax. Matched subtrees are dumped to plain data, so returned values and list-ness keep today's shape. Public fields, computed fields and public properties are visible; underscore names, pydantic API names and arbitrary non-pydantic objects are not. A throwaway prototype exists in `.scratch/selector-mechanism/prototype/` as a reference only. Spec: `.scratch/selector-mechanism/spec.md`; ADR: `docs/adr/0001-live-view-for-trace-selectors.md`.

**Blocked by:** None (can start immediately).

**Status:** ready-for-agent

- [ ] Parity test: with the old dump-based behaviour frozen as the reference, `resolve` returns equal results for every check's default key and the existing session traces, including wildcard, slice, union, descendant, multi-match, single-match and no-match cases.
- [ ] `_private`, `__class__`, `__dict__`, `model_dump`, `model_config` resolve to `NoMatch`.
- [ ] A non-pydantic object with a secret-like attribute inside `metadata` is unreachable (`NoMatch`).
- [ ] Missing-value and invalid-syntax behaviour is unchanged.
- [ ] Tests assert through `resolve` only, never on the view class.
- [ ] Filters (`[?...]`) are still rejected.
