# 01: Selector cache for parsed paths

**What to build:** `resolve` parses each distinct `*_key` string once and reuses it from a bounded cache, so repeated lookups skip the ~4 ms parse. Behaviour and returned values are identical to today. Spec: `.scratch/selector-mechanism/spec.md`; ADR: `docs/adr/0001-live-view-for-trace-selectors.md`.

**Blocked by:** None (can start immediately).

**Status:** ready-for-agent

- [ ] Repeated `resolve` calls with the same key return identical results to before.
- [ ] The cache is bounded and keyed by the key string; invalid syntax is still rejected as today.
- [ ] Existing extraction, `*_key` and JSONPath-enforcement tests pass unchanged.
- [ ] No test asserts on cache internals.
