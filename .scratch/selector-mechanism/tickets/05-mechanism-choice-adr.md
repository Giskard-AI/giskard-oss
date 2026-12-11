---
labels: [wayfinder:grilling]
status: closed
assignee: claude
blocked-by: [03-threat-model-and-trust-tiers, 04-derived-values-approach, 06-competitor-selector-approaches]
---
## Question

Which mechanism do we adopt: keep Jinja `*_expr` (#3045), switch to a restricted-language library, a live-object path walker, or a combination? Record the decision as an ADR (`docs/adr/`), with the rejected alternatives and why.

## Resolution

Decided with the user: live view over today's `jsonpath-ng` (core parser plus parse cache); `*_expr` (#3045) superseded; `*_key` not deprecated; `Trace.last` becomes a plain property; public fields and properties visible, including on custom traces. Recorded in [docs/adr/0001-live-view-for-trace-selectors.md](../../../docs/adr/0001-live-view-for-trace-selectors.md).
