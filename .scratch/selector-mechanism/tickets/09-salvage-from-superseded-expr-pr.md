---
labels: [wayfinder:grilling]
status: open
assignee: claude
blocked-by: []
---
## Question

Which parts of the superseded `*_expr` work (#3045, stacked on #3043) carry forward, and which are dropped? Candidates: `to_json_like()` and Rego receiving plain data; judge `details` always serializable; judge templates receiving raw values and joining lists themselves; list-ness decided by returned type; the default-selector parity test; the new-check scaffolding skill and README updates. Decide for each: carry forward (as its own change), drop, or already covered by the live view.
