# Support policy: giskard-llm and the giskard-llm generator

The default LLM backend of Giskard is moving to [any-llm](https://github.com/mozilla-ai/any-llm).
`giskard-llm` and the `GiskardLLMGenerator` of `giskard-agents` (generator kind `giskard_llm`)
are deprecated. Nothing is removed yet.

## What is deprecated

- the `giskard-llm` package (importing `giskard.llm` emits a `DeprecationWarning`);
- `giskard.agents.generators.GiskardLLMGenerator`, also exposed as `giskard.agents.Generator`
  (instantiating it emits a `DeprecationWarning`).

## Replacement

Use the any-llm generator of `giskard-agents`:

```sh
pip install "giskard-agents[any-llm]"
```

```python
from giskard.agents.generators import AnyLLMGenerator

generator = AnyLLMGenerator(model="openai/gpt-4o-mini")
```

Serialized configs use the `any_llm` generator kind. The provider prefixes `google/`,
`azure/` and `azure_ai/` keep working.

## Removal

`giskard-llm` is removed in the next major release of `giskard-agents`, `giskard-checks` and
`giskard-scan`. Until then:

- **Critical and security fixes only.** Deprecated components receive no feature work and no
  provider-quirk fixes.
- **Provider-quirk bugs are answered with "use the any-llm generator".** This covers
  translator problems such as Gemini thought signatures, Anthropic thinking blocks, Azure
  Foundry endpoint layouts and structured-output schema rules.
- The optional LiteLLM generator is not affected.
