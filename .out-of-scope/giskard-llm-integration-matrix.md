# giskard-llm integration matrix

Shrinking the live provider matrix for `giskard-llm` functional tests is out of scope.

## Why this is out of scope

`giskard.llm` is being deprecated in favor of any-llm, then deleted. [Pull request #3041](https://github.com/Giskard-AI/giskard-oss/pull/3041) (ENG-2347) warns once per process on first use of the `giskard.llm` top-level API and on construction of `GiskardLLMGenerator` and `LiteLLMGenerator`, and names any-llm as the replacement.

The jobs this request would shrink are `test-llm-functional` in `.github/workflows/integration-tests.yml`. Each cell calls one `giskard.llm` routing prefix. Those jobs leave with the package, so a smaller matrix for the current package is work on a surface that is going away.

Agents, checks, and scan jobs in that same workflow are a separate question. This record covers the `giskard-llm` provider matrix only.

## Prior requests

- #2695: "ci: make integration tests more frugal"
