---
labels: [wayfinder:grilling]
status: closed
assignee: claude
blocked-by: []
---
## Question

Which parts of the superseded `*_expr` work (#3045, stacked on #3043) carry forward, and which are dropped? Candidates: `to_json_like()` and Rego receiving plain data; judge `details` always serializable; judge templates receiving raw values and joining lists themselves; list-ness decided by returned type; the default-selector parity test; the new-check scaffolding skill and README updates. Decide for each: carry forward (as its own change), drop, or already covered by the live view.

## Resolution

Decided with the user: nothing from #3045 carries forward as its own change; one item becomes a spec requirement.

- `to_json_like()` and Rego plain data: dropped. The view dumps matched subtrees to plain data, so Rego's `json.dumps` sees today's shapes. A gap, if any, is fixed in the view.
- Judge `details` always serializable: dropped. An ordinary bug fix if a judge still leaks a non-serializable object after the view lands.
- Judge templates joining lists themselves: dropped. No mechanism-driven reason to touch judge prompts; it also caused the `get_inputs()` override behaviour change.
- List-ness by returned type: dropped. Today's syntax-based `_is_list_expression` rule stays. This closes the list-ness fog item.
- Default-selector parity test: carried into the spec as a required test (live view vs dump-based `resolve()` over every check's default key and the session traces), plus a hidden-names test.
- Scaffolding skill and README edits: dropped. The spec lists two doc obligations instead: `Trace` properties must be cheap and side-effect free, and DoS is not guaranteed.
