# Giskard OSS

Libraries for testing and evaluating LLM-based agents: calling models, running agent workflows, checking behaviour, scanning for vulnerabilities.

## Language

**LLM backend**:
The library that performs the actual model call for a generator. There is exactly one default LLM backend, any-llm.
_Avoid_: Backend (alone, too generic), provider layer, router, routing layer

**Replay state**:
Opaque provider data attached to a model response (for example a Gemini thought signature or an Anthropic thinking signature) that must be sent back unchanged for a later turn to be accepted.
_Avoid_: Signature, thought signature, provider metadata

**Reasoning**:
The thinking text a model returns alongside its answer. It is for display only: never judged by checks and never sent back to a model.
_Avoid_: Thinking, chain of thought

**Judged text**:
The visible answer of a message: its content and any refusal, never its reasoning. This is what checks and judges evaluate.
_Avoid_: Transcript text, message body

**Reasoning level**:
The caller's requested amount of thinking for a call. It is a request parameter, not part of any message.
_Avoid_: Thinking budget, reasoning effort
