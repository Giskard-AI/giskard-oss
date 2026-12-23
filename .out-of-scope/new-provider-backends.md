# New provider backends

Adding new provider backends to `giskard-agents` or `giskard-llm` is out of scope. If the provider is available in any-llm, use any-llm.

## Why this is out of scope

`giskard.llm` is being deprecated in favor of any-llm, then deleted. [Pull request #3041](https://github.com/Giskard-AI/giskard-oss/pull/3041) (ENG-2347) warns once per process on first use of the `giskard.llm` top-level API and on construction of `GiskardLLMGenerator` and `LiteLLMGenerator`, and names any-llm as the replacement.

A new backend adds surface to a package that is going away. It would have to be maintained, tested against a live provider, and then removed with the package. Users who need a provider can reach it through any-llm when any-llm supports it.

This record covers new provider backends only. Fixes to the providers `giskard-llm` already ships are a separate question.

## Prior requests

- #3084: "Support Bedrock model IDs in the v2 agents generator" ([pull request #3085](https://github.com/Giskard-AI/giskard-oss/pull/3085))
