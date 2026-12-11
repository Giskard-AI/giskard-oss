---
labels: [wayfinder:research]
status: open
assignee: research-subagent
blocked-by: []
---
## Question

What is the security track record of Jinja's `SandboxedEnvironment` (CVE and advisory history, known escape classes), and what residual risks does the `_StrictEnvironment` in draft PR #3045 (`core/expressions.py`) leave when selectors are untrusted? Cover code execution, data reach outside the trace, and DoS. Facts only; no recommendation.
