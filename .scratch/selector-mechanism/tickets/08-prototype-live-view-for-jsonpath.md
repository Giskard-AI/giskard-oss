---
labels: [wayfinder:prototype]
status: closed
assignee: claude
blocked-by: []
---
## Question

Can the existing `jsonpath-ng` `*_key` paths walk the live `Trace` without `model_dump()`, with plain `@property` values visible and underscore/pydantic-API names hidden, as the smallest possible change?

## Resolution

Yes. Prototype: [prototype/PROTOTYPE_live_view.py](../prototype/PROTOTYPE_live_view.py) (throwaway; run with `uv run python <path>`).

- A ~100-line read-only view (`ModelView`/`MapView`/`SeqView`) implements only what `jsonpath-ng` calls on a dict (`.get`, `[]`, `.keys()`, `len`) and wraps children lazily.
- Parity with today's `resolve()` on 7 paths (`trace.last.outputs`, `[*]`, `[-1]`, slices, missing): all equal.
- A plain `@property` that is not a `computed_field` is now selectable; today it returns `NoMatch`.
- Hidden: `_private`, `__class__`, `__dict__`, `model_dump`, `model_config` all return no match. Arbitrary non-pydantic objects in `metadata` are unreachable (`jsonpath-ng` only calls `.get` on them), so the `api_key` leak seen in the Jinja research does not apply.
- Filters: the core parser rejects `[?...]`; `jsonpath_ng.ext.parse` accepts them and works on the view once sequences are real `list` subclasses.
- Cost: `parse(key)` is ~4.1 ms per lookup; `model_dump()`+find is 0.18 ms and the live view 0.04 ms on a 300-interaction, 6 MB trace. Parsing dominates, so caching parsed paths would matter more than removing the dump.

Caveats: property getters now execute on access; `ext` adds regex (`=~`, `sub`) via stdlib `re` (ReDoS on untrusted patterns); not yet checked that `ext` parses every existing `*_key` path identically; final matched subtrees are `model_dump`ed so returned values stay plain dicts.
