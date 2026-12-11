---
labels: [wayfinder:research]
status: open
assignee: research-subagent
blocked-by: []
---
## Question

Does a maintained Python library already provide a safe string-path walker over live objects (pydantic models, properties, dicts, lists) with list wildcards, and ideally simple filters, without executing code? Check at least: glom, pydash, dpath, jsonpointer, python-box, objectpath, benedict, `operator.attrgetter`, and JMESPath / `jsonpath-ng` run over a lazy view or custom `Options`/adapter. For each: reads properties on live objects, underscore/dunder handling, wildcards, filters, string round-trip, dependencies, maintenance, Python 3.13. Facts only.
