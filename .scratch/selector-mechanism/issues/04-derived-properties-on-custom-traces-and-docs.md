# 04: Derived properties on custom `Trace` subclasses, plus docs

**What to build:** a public `@property` on a custom `Trace` subclass is selectable by `*_key`, without a `computed_field` and without appearing in dumps. A `_`-prefixed property is not. Documentation states the conventions and the security guarantee.

**Blocked by:** 02 (live view for `resolve`).

**Status:** ready-for-agent

- [ ] A custom `Trace` subclass with a public `@property` resolves through `resolve`; the value is absent from `model_dump()`.
- [ ] A `_`-prefixed property resolves to `NoMatch`.
- [ ] `Trace` docs say visible properties run on access and must be cheap and side-effect free.
- [ ] Selector docs state the guarantee: no code execution and no reach outside public `Trace` data; denial of service is not guaranteed because path depth and result size scale with the trace.
