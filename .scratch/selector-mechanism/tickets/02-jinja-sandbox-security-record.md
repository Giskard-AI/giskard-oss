---
labels: [wayfinder:research]
status: closed
assignee: research-subagent
blocked-by: []
---
## Question

What is the security track record of Jinja's `SandboxedEnvironment` (CVE and advisory history, known escape classes), and what residual risks does the `_StrictEnvironment` in draft PR #3045 (`core/expressions.py`) leave when selectors are untrusted? Cover code execution, data reach outside the trace, and DoS. Facts only; no recommendation.

## Resolution

Findings in [research/02-jinja-sandbox-security-record.md](../research/02-jinja-sandbox-security-record.md). Advisory records (GHSA, NVD, OSV) were unreachable, so CVE IDs in the file are unverified. Local probes ran on a stubbed `Trace`.
