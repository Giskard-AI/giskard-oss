---
labels: [wayfinder:research]
status: closed
assignee: research-subagent
blocked-by: []
---
## Question

Which existing, maintained Python solutions could select values from a pydantic `Trace` more safely than a sandboxed Jinja expression? Survey at least: JMESPath, CEL (`cel-python`), JSONata, JSON Logic, `glom`, `jsonpath-ng` ext filters, Rego via the already-optional `regorus`, and a plain attribute-path walker over live objects.

For each, report against these criteria: Turing-completeness and sandbox model; security advisories; whether it can read properties/derived values on live objects (or needs a dumped dict); filter support; selector round-trips as a string; dependencies, licence, maintenance activity, Python 3.13 support. Facts only; no recommendation.

## Resolution

Findings in [research/01-survey-safe-selector-alternatives.md](../research/01-survey-safe-selector-alternatives.md). GitHub advisories and OSV were unreachable, so "no advisory found" is not proof none exists.
