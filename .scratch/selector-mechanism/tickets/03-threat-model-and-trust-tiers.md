---
labels: [wayfinder:grilling]
status: open
assignee:
blocked-by: [02-jinja-sandbox-security-record]
---
## Question

What guarantee must the selector mechanism make, and for whom? Decide:
- which selector sources are untrusted in practice today (Hub-uploaded checks, LLM-generated checks, config files) versus developer-written Python;
- which properties are required (no code execution, no reach outside the trace, bounded cost) versus best-effort;
- whether OSS offers one safe-by-default mode or a trusted/untrusted split.
