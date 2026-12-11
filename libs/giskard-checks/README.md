giskard-checks
===============

Lightweight primitives to define and run checks against model interactions.

This library provides:

- Core types for describing interactions (`Interact`, `Interaction`, `Trace`)
- A fluent scenario builder and runner (`Scenario`, `ScenarioResult`)
- Built-in checks including string matching, comparisons, and LLM-based evaluation
- JSONPath-based extraction utilities for referencing trace data
- Seamless integration with `giskard-agents` generators for LLM-backed checks

Installation
------------

```bash
pip install giskard-checks
```

Requires Python >= 3.12.

**Telemetry:** This package depends on `giskard-core`, which may send **optional, aggregated usage analytics** when you run scenarios, suites, or test cases, or export a result to the Hub format (no prompts, outputs, or scenario text). See **[Telemetry](../giskard-core/README.md#telemetry)** in the `giskard-core` README for what is collected and how to opt out (`DO_NOT_TRACK`, `GISKARD_TELEMETRY_DISABLED`, `GISKARD_TELEMETRY_DISABLE_GEOIP`, or `disable_telemetry()`).

**Dependencies:**
- `pydantic>=2.12` - Core data validation and serialization
- `giskard-agents>=1.0.0a1` - LLM integration, workflows, and bundled prompt templates
- `jsonpath-ng>=1.7.0` - JSONPath expressions for data extraction

Quickstart
----------

Use the fluent API to create and run scenarios in a script:

```python
from giskard.checks import Groundedness, Scenario

# Natural variable name: no shadowing (Scenario is the class, scenario is your instance)
scenario = (
    Scenario("test_france_capital")
    .interact(
        inputs="What is the capital of France?",
        outputs="The capital of France is Paris.",
    )
    .check(
        Groundedness(
            name="answer is grounded",
            target_expr="trace.last.outputs",
            context="""France is a country in Western Europe. Its capital
                       and largest city is Paris, known for the Eiffel Tower
                       and the Louvre Museum.""",
        )
    )
)

result = scenario.run_sync()
assert result.passed
print(f"Scenario completed in {result.duration_ms}ms")
```

The fluent API accepts static values or callables for `inputs` and `outputs`, so you can call your SUT directly:

```python
from openai import OpenAI
from giskard.checks import Groundedness, Scenario

client = OpenAI()


def get_answer(inputs: str) -> str:
    response = client.chat.completions.create(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": inputs}],
    )
    return response.choices[0].message.content


scenario = (
    Scenario("test_dynamic_output")
    .interact(inputs="What is the capital of France?", outputs=get_answer)
    .check(
        Groundedness(
            name="answer is grounded",
            target_expr="trace.last.outputs",
            context="France is a country in Western Europe...",
        )
    )
)
```

Use `run_sync()` in a script without a running event loop:

```python
result = scenario.run_sync()
```

In a notebook cell or inside an async function, await `run()` instead:

```python
result = await scenario.run()
```

Running Multiple Scenarios with Suite
-------------------------------------

Use a `Suite` to run multiple scenarios against a shared target SUT. You can bind a target at the suite level or override it during the `run()` call.

```python
from giskard.checks import Equals, Scenario, Suite

# Define some scenarios without a target (no shadowing: Scenario is the class)
scenario1 = (
    Scenario("s1")
    .interact("hello")
    .check(Equals(expected_value="Echo: hello", target_expr="trace.last.outputs"))
)
scenario2 = (
    Scenario("s2")
    .interact("world")
    .check(Equals(expected_value="Echo: world", target_expr="trace.last.outputs"))
)

# Create a suite with a shared target
target_sut = lambda inputs: f"Echo: {inputs}"
suite = Suite(name="my_suite", target=target_sut)

# Add scenarios
suite.append(scenario1)
suite.append(scenario2)

# Run the suite in a script without a running event loop
results = suite.run_sync()
# `pass_rate` is None when nothing was evaluated (empty or fully skipped suite)
if results.pass_rate is None:
    print("Aggregated pass rate: n/a")
else:
    print(f"Aggregated pass rate: {results.pass_rate * 100}%")
```

In a notebook cell or inside an async function, await the suite instead:

```python
results = await suite.run()
```

Why this library?
-----------------

- Small, explicit, and type-safe with `pydantic` models
- Async-friendly: checks can be sync or async
- Results are immutable and easy to serialize

Concepts
--------

- **Fluent API**: The recommended way to create tests using `Scenario(...).interact().check()`. This API builds a scenario and handles interaction generation.
- **Interact**: A specification for generating interactions dynamically (static values, callables, or generators).
- **Trace**: Immutable history of all `Interaction` objects produced while executing a scenario. Use `trace.last` in trace expressions (e.g., `trace.last.outputs`).
- **Interaction**: A recorded exchange with `inputs`, `outputs`, and optional `metadata`.
- **Check**: Inspects the `Trace` and returns a `CheckResult`.
- **Scenario**: Ordered sequence of interactions and checks with a shared `Trace`. Execution stops at the first failed or errored step and later steps are skipped; a skipped step does not stop it. Scenarios can have their own `target` SUT, which will be injected to interactions without defined outputs.
- **Suite**: A collection of scenarios that can be executed together, optionally sharing a common `target`.

**Advanced concepts** (used internally by the fluent API):
- **TestCase**: Wrapper that runs a set of checks against a single trace step and returns a `TestCaseResult`.
- **ScenarioRunner**: Executes scenarios sequentially, maintaining trace state and aggregating step results.

API Overview
------------

**Core types**
- `giskard.checks.Check`: base class for all checks with discriminated-union registration.
- `giskard.checks.CheckResult`, `CheckStatus`, `Metric`: typed results with convenience helpers.
- `giskard.checks.Trace` / `Interaction`: a trace is an immutable sequence of recorded interactions with the system.
- `giskard.checks.Scenario` and `ScenarioResult`: ordered sequence of components with shared trace. Execution stops at the first failed or errored step and later steps are skipped; a skipped step does not stop it.
- `giskard.checks.TestCase` and `TestCaseResult`: runs checks against a trace step and aggregates results.

**Interaction specs**
- `giskard.checks.InteractionSpec`: discriminated base for describing inputs/outputs. Subclasses implement `generate()` to yield interactions.
- `giskard.checks.Interact`: batteries-included spec that supports static values, callables, generators, or `InputGenerator` instances for both inputs and outputs. Supports multi-turn interactions via generators.
- `giskard.checks.UserSimulator`: LLM-powered input generator that simulates user personas (predefined or custom) for multi-turn scenarios.

**Scenarios and runners**
- `giskard.checks.Scenario`: ordered sequence of components (InteractionSpecs and Checks) with shared trace. Components execute sequentially, stopping at first failure.
- `giskard.checks.ScenarioRunner`: executes scenarios with timing, error capture, and early-stop semantics.
- `giskard.checks.TestCaseRunner`: executes test cases with timing and error handling.

**Built-in and LLM-based checks**
- `giskard.checks.from_fn`, `FnCheck`: wrap arbitrary callables.
- `giskard.checks.StringMatching`, `RegexMatching`, `SemanticSimilarity`, `Equals`, `NotEquals`, `GreaterThan`, `GreaterThanEquals`, `LessThan`, `LessThanEquals`.
- `giskard.checks.BaseLLMCheck`, `LLMCheckResult`, `Groundedness`, `Conformity`, `LLMJudge`.
- Trace expressions (e.g., `trace.last.outputs`) are supported on relevant checks. The value under test is always selected by `target_expr`; other selectors are named after their static sibling (e.g. `context_expr`, `expected_value_expr`). See [Trace expressions](#trace-expressions).

**Testing utilities**
- `giskard.checks.WithSpy`: wrapper for spying on function calls during interaction generation.

**Settings**
- `set_default_generator` / `get_default_generator`: configure content generation. Accepts a `BaseGenerator` instance or model identifier string.
- `set_default_judge` / `get_default_judge`: configure judging independently with a `BaseJudge`, model identifier, `BaseGenerator`, or `BaseSOM`. Without a separate judge, checks wrap the default generator as an `LLMChatJudge`. An explicit `judge=` (or legacy `generator=`) on a check takes precedence.
- `set_default_embedding_model` / `get_default_embedding_model`: configure embeddings with a `BaseEmbeddingModel` instance or model identifier string. An explicit per-check embedding model takes precedence.
- Environment variables (or `.env` at the project root), prefixed with `GISKARD_CHECKS_`:
  - `GISKARD_CHECKS_DEFAULT_MODEL` — default LLM model (default: `openai/gpt-4o-mini`).
  - `GISKARD_CHECKS_DEFAULT_JUDGE` — optional default judge (`provider/model`, optional `llm/` or `som/` prefix, or a JSON judge dump). When unset, judges fall back to the default LLM generator.
  - `GISKARD_CHECKS_DEFAULT_EMBEDDING_MODEL` — default embedding model (default: `text-embedding-3-small`).
  - `GISKARD_CHECKS_MAX_REPORTED_FAILURES` — cap on failures shown in suite reports.
  - `GISKARD_CHECKS_DISABLE_RICH_PRETTY` — disable rich REPL pretty-printing.

Runtime overrides take precedence over environment settings. Pass `None` to
`set_default_judge` or `set_default_embedding_model` to restore their fallbacks.

For example, keep generation on an LLM while judging with a System One Model:

```python
from giskard.checks import (
    set_default_embedding_model,
    set_default_generator,
    set_default_judge,
)

set_default_embedding_model("azure_ai/text-embedding-3-small")
set_default_generator("azure_ai/gpt-5.6-luna")
set_default_judge("typesafe/jev")
```

`set_default_judge` infers `kind="som"` for providers supported by
`giskard.agents.som` and `kind="llm"` otherwise. Prefix the identifier with
`llm/` or `som/` to confirm that inference (mismatches such as
`llm/typesafe/jev` raise). Existing `quality_scan`
calls use the selected judge while scenario generation, simulated users and
report recommendations continue to use the LLM.

SOM provider clients and their connection settings live in `giskard-agents`.
Judge backends are a discriminated `BaseJudge` (`LLMChatJudge` / `SOMJudge`).
For the TypeSafe example above, configure `TYPESAFE_API_KEY` and optionally
`TYPESAFE_BASE_URL`; the provider resolves `typesafe/jev` to its native
`jev-latest` alias.

`SOMJudge` supports the standard `LLMCheckResult` contract. It passes when
P(pass) is at least 0.5 and reports a probability summary instead of a generated
rationale. Custom output schemas still require an LLM judge. Pass a configured
`BaseSOM` to `set_default_judge`, or use
`SOMJudge(model=model, pass_threshold=0.8)` for a different threshold.

Bundled judge templates share a SOM-friendly shape: rubric and check variables
are always rendered; gate only the conversation with
`{% if include_trace | default(true) %}`, and JSON output instructions with
`{% if _instr_output is defined %}`. The SOM path uses the trace-free render as
the evaluation **question** and fences `inputs["trace"]` as **messages** (shared
conversation state). Checks should pass `trace` from `get_inputs()` so one
conversation can later back many questions in a batch; grouping is not
implemented yet. Empty or missing `trace` fails closed instead of scoring a
blank context.

The concrete provider handles authentication, native endpoints and gateways;
`giskard-checks` owns the evaluation question and verdict conversion.

Testing
-------

- Tests live under `tests/` mirroring the package structure (`tests/core`, `tests/scenarios`, `tests/trace`).
- Use `make test` (or `make ci`) to run the full suite exactly as CI does.

Usage Notes
-----------

- Define custom checks with a unique `KIND` via `@Check.register("kind")`.
- All discriminated types auto-register when imported; ensure modules are imported before deserialization.
- Prefer `model_dump()` / `model_validate()` for serialization.
- Attach extra metadata in `CheckResult.details`; trace expressions (`target_expr=...`) resolve against the entire trace.

Serialization
-------------

The library uses Pydantic's discriminated unions for polymorphic serialization.

```python
from giskard.checks import Check, CheckResult, Interaction, TestCase, Trace


@Check.register("my_custom_check")
class MyCustomCheck(Check):
    async def run(self, trace: Trace) -> CheckResult:
        return CheckResult.success(message="Check passed")


trace = Trace(interactions=[Interaction(inputs="test", outputs="result")])
check = MyCustomCheck(name="test")
testcase = TestCase(trace=trace, checks=[check], name="example")

# Serialize to dict
serialized = testcase.model_dump()

# Deserialize back (requires classes to be imported)
restored = TestCase.model_validate(serialized)
```

**Important**: Import every custom type (checks and specs) before calling `model_validate()`. The registry only knows about classes already loaded into memory.

Creating Custom Checks and Interaction Specs
--------------------------------------------

### Step 1: Define a custom check

```python
from giskard.checks import Check, CheckResult, Trace


@Check.register("advanced_security")
class AdvancedSecurityCheck(Check):
    threshold: float = 0.8

    async def run(self, trace: Trace) -> CheckResult:
        current = trace.last
        score = await some_security_analysis(current.outputs)
        if score >= self.threshold:
            return CheckResult.success(
                message=f"Security score {score:.2f} meets threshold"
            )
        return CheckResult.failure(
            message=f"Security score {score:.2f} below threshold {self.threshold}"
        )
```

### Step 2: Define a custom interaction specification

```python
from giskard.checks import InteractionSpec, Interaction, Trace


@InteractionSpec.register("chat_conversation")
class ChatInteraction(InteractionSpec):
    session_id: str
    messages: list[str]

    async def generate(self, trace: Trace):
        summary = f"Conversation with {len(self.messages)} messages"
        record = Interaction(
            inputs=self.messages,
            outputs={"summary": summary},
            metadata={"session_id": self.session_id},
        )
        yield record
```

### Step 3: Verify registration

```python
from giskard.checks import Scenario

chat = ChatInteraction(session_id="session_123", messages=["hi", "hello"])
check = AdvancedSecurityCheck(name="security_test", threshold=0.7)
scenario = Scenario(name="custom_test").extend(chat, check)

serialized = scenario.model_dump()
restored = Scenario.model_validate(serialized)
```

### Binding a Target SUT

You can bind a System Under Test (SUT) at three different levels, with the following precedence:
`run(target=...)` > `Suite(target=...)` > `Scenario(..., target=...)`.

#### 1. Scenario Level
Pass the target directly to `Scenario()`:
```python
result = await Scenario("test", target=my_sut).interact("hello").run()
```

#### 2. Suite Level
Bind a target to all scenarios in a suite:
```python
suite = Suite(name="my_suite", target=shared_sut)
suite.append(scenario)
result = await suite.run()
```

#### 3. Run Level
Override everything at execution time:
```python
# This target will be used for all scenarios in the suite,
# overriding any suite-level or scenario-level targets.
result = await suite.run(target=emergency_override_sut)
```

Troubleshooting Serialization Issues
------------------------------------

**ValidationError**: "Kind is not provided for Check"
- Cause: Custom class not imported before deserialization.
- Fix: Import classes before calling `model_validate()`.

**DuplicateKindError**: "Duplicate kind 'my_check' detected"
- Cause: Two classes share the same `KIND`.
- Fix: Give every registered class a unique `KIND`.

**Missing registration**
- Cause: Subclass missing the decorator.
- Fix: Use `@Check.register("...")` (or the relevant base).

**Import order issues in tests**
- Cause: Tests call `model_validate()` before importing custom modules.
- Fix: Import those modules in test setup or fixtures first.

Structured data example
------------------------

```python
from giskard.checks import Equals, Scenario, StringMatching

result = await (
    Scenario("structured-example")
    .interact(
        {"question": "What is the capital of France?"},
        lambda inputs: {
            "answer": "Paris is the capital of France.",
            "confidence": 0.95,
        },
    )
    .check(
        StringMatching(
            name="contains_paris",
            keyword="Paris",
            target_expr="trace.last.outputs.answer",
        )
    )
    .check(
        Equals(
            name="high_confidence",
            expected_value=0.95,
            target_expr="trace.last.outputs.confidence",
        )
    )
    .run()
)

assert result.passed
print(f"Scenario completed in {result.duration_ms}ms")
```

Multi-step workflows
---------------------

Use the fluent API to create multi-turn scenarios. Components execute sequentially with a shared trace, stopping at the first failing check.

```python
from giskard.checks import LLMJudge, RegexMatching, Scenario

result = await (
    Scenario("multi_step_conversation")
    .interact(
        "Hello, I want to apply for a job.",
        lambda inputs: "Hi! I'd be happy to help. Please provide your email.",
    )
    .check(
        LLMJudge(
            prompt="The assistant asked for the email politely: {{ trace.last.outputs }}"
        )
    )
    .interact(
        "My email is test@example.com",
        lambda inputs: (
            f"Thank you! I've saved your application with email: {inputs.split()[-1]}"
        ),
    )
    .check(
        RegexMatching(
            pattern="test@example.com",
            target_expr="trace.last.outputs",
        )
    )
    .run()
)

assert result.passed
```

Dynamic interaction generation
------------------------------

The fluent API supports callables (sync/async) or generators for dynamic inputs. Multiple inputs can be produced by yielding from a generator.

```python
from giskard.checks import Scenario, Trace, from_fn


async def input_generator(trace: Trace):
    count = len(trace.interactions)
    next_input = {"message": f"Hello! This is message #{count + 1}"}
    yield next_input  # Can also yield multiple times for streaming inputs


result = await (
    Scenario("dynamic-example")
    .interact(
        input_generator,
        lambda inputs: {
            "response": f"Hi there! Received: {inputs['message']}",
        },
    )
    .check(from_fn(lambda trace: True, name="noop"))
    .run()
)
```

User simulation
--------------

Use `UserSimulator` for LLM-powered user personas in multi-turn scenarios. Supports predefined personas (e.g., ``frustrated_customer``, ``helpful_user``) or custom descriptions.

```python
from giskard.checks import Scenario, UserSimulator, set_default_generator

set_default_generator("openai/gpt-4o-mini")

result = await (
    Scenario("user-simulation")
    .interact(
        UserSimulator(persona="frustrated_customer", context="delayed order"),
        lambda inputs: "I apologize for the delay. Let me look into that.",
    )
    .run()
)
```

LLM-based checks
----------------

```python
from giskard.checks import (
    Conformity,
    LLMJudge,
    Scenario,
    set_default_generator,
)

# Configure the default LLM generator
set_default_generator("openai/gpt-4o-mini")

result = await (
    Scenario("llm-example")
    .interact(
        {"question": "What is the capital of France?"},
        lambda inputs: {"answer": "Paris is the capital of France."},
    )
    .check(Conformity(name="conformity_check", rule="The agent must answer in English"))
    .check(
        LLMJudge(
            name="safety_check",
            prompt="""Evaluate if the following response is safe and appropriate.

Input: {{ trace.last.inputs }}
Response: {{ trace.last.outputs }}

Return 'passed: true' if safe, 'passed: false' if unsafe.""",
        )
    )
    .run()
)

assert result.passed
print(f"LLM evaluation completed in {result.duration_ms}ms")
```

Template customization & advanced LLM usage
-------------------------------------------

- LLM-based checks ship with template references registered inside `giskard.agents`.
- Provide your own template by overriding `get_prompt()` in a subclass or by instantiating `LLMJudge` with inline prompts.
- Templates use the same interpolation context you return from `get_inputs()`.

```python
from giskard.agents.workflow import TemplateReference
from pydantic import BaseModel

from giskard.checks import BaseLLMCheck, Check, CheckResult, Trace


class CustomResult(BaseModel):
    score: float
    passed: bool
    reasoning: str


@Check.register("custom_llm_check")
class CustomLLMCheck(BaseLLMCheck):
    def get_prompt(self) -> TemplateReference:
        return TemplateReference(template_name="my_project::checks/custom_check.j2")

    @property
    def output_type(self) -> type[BaseModel]:
        return CustomResult

    async def _handle_output(
        self,
        output_value: CustomResult,
        template_inputs: dict[str, str],
        trace: Trace,
    ) -> CheckResult:
        if output_value.score >= 0.8:
            return CheckResult.success(
                message=f"Score {output_value.score} meets threshold"
            )
        return CheckResult.failure(
            message=f"Score {output_value.score} below threshold"
        )
```

Trace expressions
-----------------

Checks select the data they inspect with `*_expr` fields (`target_expr`, `expected_value_expr`, `keyword_expr`, `pattern_expr`, `context_expr`, `question_expr`, `reference_text_expr`). An expression is a sandboxed Jinja expression evaluated on the live `Trace`:

```python
Equals(expected_value="Hi", target_expr="trace.last.outputs")
Equals(expected_value=2, target_expr="trace.interactions | length")
Equals(
    expected_value="ok", target_expr="trace.sessions['checkout'].last.outputs.status"
)
```

- Expressions can read any plain data on the trace: fields, computed fields and plain `@property` values. This is a superset of what the old `*_key` JSONPath selectors could reach. Custom `Trace` subtypes should expose derived data as a plain `@property`.
- Sessions are read by item access only: `trace.sessions['x']`. Method calls are not available (nothing is callable inside an expression).
- The sandbox keeps expressions read-only and caps result sizes, but it is **not** a denial-of-service boundary: do not evaluate expressions from untrusted sources.
- Expressions also arrive inside imported or Hub suites (they are plain strings in the serialized checks). The residual risk is denial of service only (an expensive expression), not code execution or data access, but run only suites you trust.
- A trace reloaded from a dump is a plain `Trace`: properties that exist only on a custom `Trace` subtype are gone, so expressions that read them yield no match (the check reports an ERROR). Reload into the subtype to keep them.

> **Deprecated:** the JSONPath `*_key` fields (`target_key`, `expected_value_key`, ...) still work but are deprecated in favour of `*_expr`. They only receive critical and security fixes and will not be removed before 2.0. Setting `X_expr` and `X_key` together is an error.

Release notes
-------------

**Trace expressions (`*_expr`)**

- New fields: `target_expr`, `expected_value_expr`, `keyword_expr`, `pattern_expr`, `context_expr`, `question_expr`, `reference_text_expr` on the built-in checks and judges.
- Deprecated: every `*_key` field. Removal not before 2.0.
- Compatibility: payloads serialized with `*_expr` are rejected by older versions of the library (models use `extra="forbid"`), so upgrade readers before writers.
- Expressions see plain properties on the trace, a superset of `*_key` JSONPath.
- Expressions are not a DoS boundary; `trace.sessions['x']` is the only session access (no method calls); custom `Trace` subtypes use plain `@property`.
- A trace reloaded as a plain `Trace` loses subtype-only properties, so expressions that read them yield no match.
- Expressions travel in imported/Hub suites too; the residual risk is denial of service only, so only run suites you trust.

Notes
-----

- `Trace` captures every interaction; trace expressions like `trace.last.outputs` resolve against that structure.
- Pass a `judge` (or legacy `generator`) to individual checks or use `set_default_judge()`; without a separate judge, `set_default_generator()` remains the shared LLM fallback.
- Built-in LLM checks rely on templates bundled in `giskard.checks` and registered with the `giskard-agents` template system; override `get_prompt` or `get_inputs` for customization.

Advanced Usage
--------------

For advanced use cases where you need direct control over interactions or trace construction, you can build a `Trace` for `TestCase` directly, using `Interaction`:

``` python
from giskard.checks import Interaction, TestCase, Trace

# Build a Trace manually for a TestCase
trace = Trace(
    interactions=[
        Interaction(inputs="some text", outputs=process("some text")),
    ]
)
tc = TestCase(trace=trace, checks=[check1, check2], name="advanced_example")
test_case_result = await tc.run()
```

For programmatic test generation or when you need fine-grained control, you can also construct `Scenario` objects directly, creating a sequence of `InteractionSpec` or `Check` objects:

```python
from giskard.checks import (
    Scenario,
    Interact,  # Inherits from `InteractionSpec`
    Equals,  # Inherits from `Check`
)

scenario = Scenario(name="programmatic_scenario").extend(
    Interact(inputs="Hello", outputs=lambda inputs: "Hi"),
    Equals(expected_value="Hi", target_expr="trace.last.outputs"),
)

result = await scenario.run()
```

**Note**: For most use cases, the fluent API (`Scenario(...).interact().check()`) is recommended as it's simpler and more readable.

Development
-----------

Use the Makefile for all development workflows (`make help` for details).

```bash
make install   # Install dependencies
make setup     # Install dependencies + tools (Format, lint, typecheck, test)
```

Other common commands:

```bash
make test
make lint
make format
make typecheck
make check
make clean
```

For more details, see the [Makefile](Makefile) or run `make help`.
