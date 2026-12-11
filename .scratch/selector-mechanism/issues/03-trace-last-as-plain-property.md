# 03: `Trace.last` as a plain property

**What to build:** `Trace.last` stops being a `computed_field` and becomes a plain `@property`. `trace.last.outputs` and other existing paths keep resolving through the live view. Dumps no longer contain `last`, and older dumps that do contain it still load.

**Blocked by:** 02 (live view for `resolve`).

**Status:** ready-for-agent

- [ ] `trace.last` still returns the last interaction, or `None` for an empty trace.
- [ ] `Trace.model_dump()` contains no `last` key.
- [ ] A dump containing `last` still loads into a `Trace`.
- [ ] Every existing `*_key` path using `last` resolves to the same value as before.
- [ ] The `Trace` docstring no longer calls `last` a computed field.
