---
labels: [wayfinder:grilling]
status: open
assignee:
blocked-by: [01-survey-safe-selector-alternatives, 07-existing-live-object-path-walkers]
---
## Question

Where do derived values (`last.outputs`, counts, session lookups) come from, so no `computed_field` duplication or full dump is needed? Options include properties on `Trace` read via a live-object walker, functions in an expression language, or named views. Decide the approach and who owns the list of readable derived values.
