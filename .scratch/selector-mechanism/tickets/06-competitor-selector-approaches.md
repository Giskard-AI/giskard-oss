---
labels: [wayfinder:research]
status: closed
assignee: research-subagent
blocked-by: []
---
## Question

How do comparable LLM evaluation and tracing frameworks let users point a check at a value inside a trace or run (including list wildcards, filtering and derived values), and how do they handle untrusted selectors? Cover at least: promptfoo, DeepEval, Ragas, Inspect AI, LangSmith, Langfuse, Arize Phoenix, OpenAI Evals/graders, MLflow evaluate, Braintrust. For each: selector syntax, engine (JSONPath, Jinja/mustache, JMESPath, plain Python callables, fixed fields), whether selectors can be serialized and shared, and any stated sandboxing. Facts only, cite primary docs or source.

## Resolution

Findings in [research/06-competitor-selector-approaches.md](../research/06-competitor-selector-approaches.md). `gh api` was refused for these repos, so the agent read wheels, sdists and raw GitHub files. Docs sites (promptfoo.dev, Langfuse, MLflow, Braintrust, OpenAI) were not read; dependent claims are marked "not verified".
