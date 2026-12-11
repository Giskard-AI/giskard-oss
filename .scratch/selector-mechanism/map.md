---
labels: [wayfinder:map]
status: open
---
# Map: Safe, fast value selection from a Trace (beyond JSONPath `*_key` and Jinja `*_expr`)

## Destination

A **spec** (plus one **ADR** recording the mechanism choice) for how giskard-checks selects values from a `Trace`. The mechanism must read derived values (e.g. `last.outputs`) without `computed_field` duplication or a full `model_dump`, and must be safe enough for untrusted selector strings. Implementation is out of this map.

## Notes

- Domain: `libs/giskard-checks`. Today `resolve()` in `core/extraction.py` runs `jsonpath-ng` on `trace.model_dump()` for every lookup.
- Draft PR #3045 (`feature/trace-expressions`, stacked on #3043) adds `*_expr` fields: a sandboxed Jinja expression evaluated on the live `Trace`. It admits its caps are "not a DoS boundary". It supersedes closed #3044 (`path_document`).
- Priorities from the user: (1) derived values are most important; (2) filters are nice to have; (3) performance is negligible next to LLM calls; (4) threat model is mixed: selectors may be untrusted (Hub or LLM-authored) but the OSS is also used on trusted content, so balance safety against ergonomics.
- Decided: live view over `jsonpath-ng`; `*_expr` (#3045) is superseded and `*_key` stays (see the ADR).
- No GLOSSARY.md or tracker doc exists in the repo. This map uses the local-markdown tracker in `.scratch/selector-mechanism/` (nothing committed).
- Research tickets write findings to `research/` here. They are not pushed to a branch (this session may only push to its dev branch).

## Decisions so far

<!-- one line per closed ticket: [title](tickets/NN-slug.md): gist -->

- [Mechanism choice, recorded as an ADR](tickets/05-mechanism-choice-adr.md): live read-only view over today's `jsonpath-ng` (core parser, parse cache); `*_expr` superseded, `*_key` not deprecated; `Trace.last` becomes a plain property; guarantee is no code execution and no reach outside public `Trace` data, DoS not guaranteed. ADR: `docs/adr/0001-live-view-for-trace-selectors.md`.
- [Threat model and trust tiers](tickets/03-threat-model-and-trust-tiers.md) and [Derived-values approach](tickets/04-derived-values-approach.md): absorbed by the mechanism choice (no trust split; derived values are public properties on `Trace`).
- [Prototype: live view for jsonpath-ng](tickets/08-prototype-live-view-for-jsonpath.md): a ~100-line read-only view lets today's `jsonpath-ng` paths walk the live `Trace`: parity on 7 paths, plain `@property` values selectable, underscore/API names hidden, filters via `jsonpath_ng.ext`. `parse()` (4 ms) dominates cost, not the dump (0.2 ms).
- [Competitor selector approaches](tickets/06-competitor-selector-approaches.md): most frameworks use fixed fields or arbitrary code; Arize Phoenix is the precedent for restricted selectors (jsonpath-ng strings behind an AST allowlist, no `..`/filters/unions, 1000-char cap); none surveyed use JMESPath or Jinja for trace selection; promptfoo's inline JS "is not a sandbox".
- [Existing live-object path walkers](tickets/07-existing-live-object-path-walkers.md): no maintained library gives live-property reads + underscore blocking + string wildcards + filters. `glom` reads properties and has string `*`/`**` but no underscore filter or string filters; JMESPath, `jsonpath-ng` and `python-jsonpath` work over a ~15-line lazy wrapper (wrapper owns the underscore policy). `objectpath` is dormant and reaches dunders.
- [Survey safe selector alternatives](tickets/01-survey-safe-selector-alternatives.md): JMESPath, CEL, JSONata, jsonpath-ng, Rego and JSON Logic only read dicts/lists (a dumped copy), so none sees pydantic properties; only `glom` reads live objects (no underscore filtering, specs are Python objects). JMESPath and CEL are non-Turing-complete with string filters; JSONata is Turing-complete; `celine-regorus` is third-party, stale and has no timeout.
- [Jinja sandbox security record](tickets/02-jinja-sandbox-security-record.md): Jinja 3.1.6 has fixed every known sandbox escape (all via format/`|attr` paths bypassing attribute checks), but the PR's caps leave DoS open (100 MB strings in ~1s via filters, 13.8s big-int chains, no timeout) and any public attribute on objects in `metadata` is readable.

- [Salvage from the superseded `*_expr` PR](tickets/09-salvage-from-superseded-expr-pr.md): nothing carries forward as its own change (`to_json_like()`, serializable judge `details`, judge list joining, return-type list-ness, scaffolding/README all dropped); only the default-selector parity test becomes a required spec test, alongside a hidden-names test. List-ness stays syntax-based.

## Not yet specified

- Error and missing-value semantics (`NoMatch` vs raise); likely unchanged from today, to confirm when writing the spec.
- The spec itself: view rules, `Trace` property conventions, parse cache, migration of `Trace.last`, tests required.

## Out of scope

- Implementing the mechanism or landing/reworking PR #3045.
- Hardening Jinja templates in `giskard-agents` (a different surface).
- Filters (`[?...]`) via `jsonpath_ng.ext`: deferred; it adds regex and arithmetic operators. Revisit as its own effort if needed.
