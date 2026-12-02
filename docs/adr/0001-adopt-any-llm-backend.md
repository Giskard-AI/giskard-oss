---
status: proposed
---

# Adopt any-llm as the single LLM backend and OpenAI-shaped types; retire giskard-llm

giskard-llm (built in April 2026 as a lean LiteLLM replacement) owned provider routing, per-provider translators and its own message types. Nearly all its churn was translator bug-fixing (Gemini thought signatures, Anthropic thinking, Foundry quirks). We adopt `any-llm-sdk` (Apache-2.0, Mozilla.ai) as the only LLM backend and use its OpenAI-shaped types directly, with no adapter between them and ours. Evaluation semantics (judged text, transcript, refusal detection) and small constructors become free functions in `giskard.core.messages`. `giskard-llm` is retired with a final warning-only release and no re-exports.

Validated live before deciding: Azure AI Foundry (completion, tools, structured output, embeddings with `dimensions`, custom `http_client` and `default_headers`, DeepSeek-V4-Pro), Anthropic with thinking, and Gemini thinking with parallel tool calls, all replaying correctly through any-llm's own message objects.

## Rollout: phased, deprecate before removing

1.x minors add an opt-in any-llm generator (with a transitional adapter to the existing message types) and deprecate `giskard-llm` and `GiskardLLMGenerator`, which stay supported for critical and security fixes only. The next major removes `giskard-llm`, drops the adapter, and switches the public message types. `giskard-core` only gains `giskard.core.messages`, so it gets a minor.

## Considered Options

- **Keep giskard-llm.** Rejected: we would keep maintaining translators for every provider quirk.
- **Keep our message types on top of any-llm.** Rejected: needs a conversion adapter and a second carrier for replay state (`extra_content`), duplicating what any-llm's types already hold.
- **A gateway (OpenRouter, Portkey, Bifrost).** Rejected: hosted or proxy services, not a library.
- **LiteLLM.** Kept only as an optional extra in `giskard-agents`; not the default after the March 2026 supply-chain incident.

## Consequences

- Breaking change for every lib that imports `giskard.llm.types`, and for downstream code that constructs giskard messages or configures providers directly.
- any-llm rejects dated Azure `api_version` values; the generator drops them with a logged warning, or maps `preview` to the `default_query` value when requested.
- Public message types become any-llm's (OpenAI-shaped), so any-llm's schema changes reach our API; the dependency is range-pinned.
- Installing any-llm pulls in `openai`, `anthropic`, `rich` and `opentelemetry-api` even without extras.
