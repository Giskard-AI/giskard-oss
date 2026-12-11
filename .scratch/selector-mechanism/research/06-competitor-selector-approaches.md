# 06: How comparable eval/tracing frameworks select values from a trace or run

Ticket: `tickets/06-competitor-selector-approaches.md`. Facts only; no recommendation.

## Method and source conventions

Primary sources only. Python projects were read from their published wheels on PyPI (unzipped, never executed). promptfoo was read from `src/` and `site/docs/` on `raw.githubusercontent.com` (`main`, fetched 2026-12-11). LangSmith docs were read from `langchain-ai/docs` (`src/langsmith/*.mdx`, `main`). OpenAI Evals was read from `openai/evals` (`main`) and the `openai` Python SDK wheel.

Citation format: `pkg@version path:line` for wheels. `gh api` to these repos was refused by the session, so line numbers refer to the wheel contents, not git blame. Docs sites (promptfoo.dev, developers.openai.com, docs.smith.langchain.com, braintrust.dev, langfuse.com, mlflow.org, arize.com) were not read. Where the only available source is such a site, the item is marked **not verified**.

Versions read: promptfoo 0.127.0 (npm) plus `main`; deepeval 4.3.7; ragas 0.4.4; inspect-ai 0.3.297; langsmith 0.16.12; langfuse 5.3.0; arize-phoenix 22.3.0; mlflow-skinny 3.18.1; braintrust 0.56.0; autoevals 0.6.1; openai (latest wheel at fetch time).

## Comparison table

| Framework | What is selected from | Selector syntax | Engine | List wildcards | Filtering | Derived values | Serializable and shareable | Stated sandboxing of selectors |
|---|---|---|---|---|---|---|---|---|
| promptfoo | Provider output; for trace assertions, OTel spans | Inline JS expression string (`output.category`); glob `pattern` plus `attributes` for span assertions | JS `new Function`; glob matcher for spans | Via JS (`.map`); `*` glob on span names only | JS (`.filter`); span `pattern`/`attributes`; `min`/`max` counts | Yes, arbitrary JS or `file://` JS/Python | Yes, YAML strings and `file://` refs; functions only via Node API | `--safe-mode` rejects inline JS; docs say it "is not a sandbox" |
| DeepEval | `LLMTestCase` fields; spans/trace for trace metrics | Fixed enum members (`SingleTurnParams`) | Fixed fields | None in selector (fields are already lists) | None | Via Python code that builds the test case or `update_current_span(...)` | Test cases are data; metrics are Python objects | None stated for selectors |
| Ragas | `SingleTurnSample` / multi-turn sample columns | Column names; `column_map` dict renames | Fixed fields | None | None | Via Python converters (`convert_to_ragas_messages`) | Dataset rows are data | None stated for selectors (SSRF guard for dataset image URLs) |
| Inspect AI | `TaskState` + `Target` passed to scorer; for log analysis, `EvalLog` | Python scorer callable; log analysis uses JSONPath strings or a `value` callable | Python callables; `jsonpath_ng.ext` for dataframe columns | `[*]`, `*` exist in jsonpath-ng, but are listed as unsupported by the schema validator | `[?...]` exists in jsonpath-ng, listed as unsupported by the validator | Python callables; `value=` hook | JSONPath strings in column specs are plain strings; scorers are code | None for selectors; `str.format` templates for judge prompts |
| LangSmith | Run/Example: `inputs`, `outputs`, `reference_outputs`, `attachments` | Fixed argument names on evaluator functions; mustache/f-string variables mapped in UI; run filter query language | Python callables; mustache; server-side filter DSL | Not in selector; UI mapping picks parts of input/output | `filter` / `trace_filter` / `tree_filter` DSL (`eq`, `has`, `and`) and search-bar syntax | Python/JS code evaluators | Online evaluator config and saved filters are stored server-side | Code evaluators: restricted Pyodide (no network) or LangSmith sandbox |
| Langfuse | Observation `input`, `output`, `metadata`, `tool_calls`, `expected_output`, `experiment_item_metadata` | Fixed `source` enum plus optional `jsonPath` (must start with `$`) | JSONPath, server-side (jsonpath-plus per SDK docstring) | `$[*].name` shown in the `tool_calls` docs | Filter syntax inside JSONPath not specified in the SDK | Python evaluator functions in SDK; no derived values in the mapping | Mapping objects are API data (`PromptVariableMappingInput`) | **Not verified** (server is not in the wheel) |
| Arize Phoenix | Evaluator context dict; spans (query DSL) | `path_mapping`: restricted JSONPath; span filter: Python-expression syntax | `jsonpath_ng` with AST allowlist; Python `ast` validated then compiled to SQL | `[*]` and slices allowed | Span filter DSL (comparisons, quantifiers over elements); none in `path_mapping` | Span query `select(...)`; limited | `InputMapping` is a stored DB type; filters are strings | Allowlist validation; length cap 1000; code evaluators run in sandbox backends |
| OpenAI Evals / graders | Dataset row (`item`) and model output (`sample`) | `{{item.x}}`, `{{sample.output_text}}`, `sample.output_json` (graders API); `{key}` and `input_outputs` (legacy evals) | Template substitution (API); `str.format` (legacy) | **Not verified** in primary source | **Not verified** | `python` grader runs user source; no selector-level derivation | Grader configs are API JSON | `python` grader sandboxing **not verified** from SDK |
| MLflow | Trace dict (CLI); scorer args `inputs`/`outputs`/`expectations`/`trace`/`session` | Dot paths with `*` and backticks (CLI); fixed scorer param names; `{{ var }}` in judge prompts | Custom Python (not a JSONPath lib); callables; regex substitution | `*` over dict values or list items | `Trace.search_spans(span_type, name, span_id)` | Python scorer code | Scorers serialize with source via `exec()` | Server never reconstructs custom scorer code; opt-in flag elsewhere |
| Braintrust | Scorer args `input`, `output`, `expected`, `metadata`, `trace` | Fixed scorer args; CLI `--filter path=regex`; `trace.get_spans(filters=...)` | Python callables; dotted-path + regex; BTQL (server) | None in selectors | `SpanFilters` (type, name, error, metadata, duration) | Python scorer code; autoevals mustache | Scorers are code; filters are dict/strings | None stated for selectors |

## Per-framework notes

### promptfoo

- **Engine for value selection is inline JavaScript.** Assertions accept `transform: output.category`, "Select the 'category' key from output json" (`site/docs/configuration/guide.md:694`). Transform strings may be multi-statement; single-line strings get an implicit `return` (`src/util/transform.ts:150-155`).
- **Inline code is built with `new Function(inputType, 'context', 'process', ...)`** (`src/util/transform.ts:150`). No VM or isolate wrapper is visible in that file. Transforms can also be `file://x.js:fn` or `file://x.py:fn` (`guide.md:705-745`) or functions (Node API only; stripped to markers for persistence, `transform.ts` `TRANSFORM_KEYS` list).
- **Same mechanism for derived values and list handling.** `contextTransform` examples use `output.citations.join("\n")` and `context.metadata.retrieved_docs.map(d => d.content).join("\n")` (`site/docs/configuration/expected-outputs/model-graded/index.md`, lines ~535 and ~596); it must return a non-empty string or array of non-empty strings.
- **HTTP provider extraction** uses the same style: `transformResponse: 'json.choices[0].message.content'` (`site/docs/providers/http.md:374`).
- **Trace selectors are a separate, declarative layer.** `trace-span-count`, `trace-span-duration`, and `trajectory:*` assertions take a glob `pattern` (`*` any chars, `?` one char, case-insensitive) plus optional `attributes`, and `min`/`max` bounds (`site/docs/configuration/expected-outputs/deterministic.md:1136-1185`, `776-830`). Tool names are read from attributes such as `tool.name`, `function.name`, `ai.toolCall.name` (same file, line ~783).
- **Sandboxing.** `isSafeMode()` makes inline JS throw `SafeModeError` and tells users to use a file reference (`transform.ts:145-149`; `src/util/safeMode.ts`). The source comment says it "is not a sandbox: file callbacks and other execution surfaces remain enabled". The docs say the same: "not a sandbox and does not make untrusted configurations safe to run" (`site/docs/configuration/expected-outputs/javascript.md:19`).

### DeepEval

- **Selection is by fixed field.** `SingleTurnParams` is an enum of `input`, `actual_output`, `expected_output`, `context`, `retrieval_context`, `metadata`, `tags`, `tools_called`, `expected_tools`, and MCP fields (`deepeval@4.3.7 test_case/llm_test_case.py:181-195`). `ToolCallParams` is `input_parameters` / `output` (line 209).
- **G-Eval** takes `evaluation_params: Optional[List[SingleTurnParams]]`; an empty list raises, and `None` means "the trace" is judged (`metrics/g_eval/g_eval.py:80,94,62`).
- **Tracing path:** `@observe(metrics=[...])` attaches metrics to a span (`tracing/tracing.py:1105-1109`), and `update_current_span(input=, output=, retrieval_context=, tools_called=, ...)` writes the same fixed fields onto the span (`tracing/context.py:121-137`). Trace-aware metrics such as `TaskCompletionMetric` serialize the whole trace dict into an LLM prompt (`metrics/task_completion/task_completion.py:238-242`) rather than selecting values.
- **No selector language, no stated sandboxing** found in the package for selectors. `getattr(test_case, param.value, None)` is the access pattern (`classifiers/utils.py:329`), constrained to enum values.

### Ragas

- **Fixed schema fields.** `SingleTurnSample` has `user_input`, `retrieved_contexts`, `reference_contexts`, ids, `response`, `multi_responses`, `reference`, `rubrics`, and more (`ragas@0.4.4 dataset_schema.py:54-94`). Metrics declare `_required_columns` (for example `ToolCallAccuracy` needs `user_input`, `reference_tool_calls`; `metrics/_tool_call_accuracy.py:49-53`).
- **The only user-facing remapping is `column_map: Dict[str, str]`** that renames dataset columns (`evaluation.py:361,401-403`; `validation.py:14-20`). Example in docstring: `{"contexts": "contexts_v1"}`.
- **Trace ingestion is code**, e.g. `convert_to_ragas_messages` in `integrations/langgraph.py:9` and a LangSmith dataset uploader (`integrations/langsmith.py`). No path language.
- **Untrusted-input handling that exists is unrelated to selectors:** `_safe_fetch.py` is an SSRF-guarded downloader "for URLs taken from untrusted dataset content" (module docstring).

### Inspect AI

- **Scorers are Python callables** over `TaskState` and `Target` (`inspect_ai@0.3.297 scorer/_target.py:4`, `solver/_task_state.py:134`); built-ins such as `match`, `includes` are code (`scorer/_match.py:9,46`).
- **Judge templates use `str.format`**, not Jinja: `template.format(question=..., ...)` (`scorer/_model.py:729`). The code neutralizes delimiters in dataset-controlled inputs and drops a reserved `grader_nonce` key from sample metadata (`_model.py:700-710`).
- **JSONPath exists only for log analysis.** `Column(path=...)` accepts a JSONPath string or `JSONPath` object, parsed with `jsonpath_ng.ext.parse` (`analysis/_dataframe/columns.py:7,36,56`); a `value` callable post-processes (lines 41-43 docstring). `validate.py:148-152` lists `Filter`, `Where`, `Slice`, and `Wildcard` as `UNSUPPORTED` for schema validation. That list is used by `jsonpath_in_schema` to check paths against the log schema; the docstring says `[*]` "is not validated" (lines 144-146). The source does not say these constructs are rejected at parse time; **only that they are excluded from schema validation**.
- **No stated sandboxing of selectors.**

### LangSmith

- **SDK evaluators use fixed argument names.** The evaluator wrapper accepts any subset of `run`, `example`, `inputs`, `outputs`, `reference_outputs`, `attachments` and binds by parameter name (`langsmith@0.16.12 evaluation/evaluator.py:634-700`). Mappings: `inputs -> example.inputs`, `outputs -> run.outputs`, `reference_outputs -> example.outputs`.
- **Run queries use a server-side filter DSL.** `list_runs(filter=, trace_filter=, tree_filter=)` with examples such as `and(eq(run_type, "chain"), gt(latency, 10))` and `has(tags, "beta")` (`client.py:4277-4279` and docstring). Operators documented in `src/langsmith/trace-query-syntax.mdx` (`eq`, `neq`, `has`, `and`, `or`, `like`, ...). The UI search bar has a second syntax (`metadata.plan_type:enterprise`) and the UI converts the older DSL to it (`online-evaluations-llm-as-judge.mdx:62-72`).
- **Online LLM-judge variables** use mustache (default) `{{var}}` or f-string `{var}` and are mapped in a UI dropdown "to the relevant parts of the input, output, or reference output" (`src/langsmith/llm-as-judge.mdx:66-72`); attachments use `{{attachment.file_name}}` (`online-evaluations-llm-as-judge.mdx:131`).
- **Code evaluators** access `run['inputs']`, `run['outputs']`, `example['outputs']` (`code-evaluator-ui.mdx:46`). Restricted evaluators allow stdlib plus numpy, pandas, jsonschema and "cannot access the internet" (lines 27-39); "advanced" evaluators run "in an isolated LangSmith sandbox for up to 120 seconds" with egress policy and a secret-injecting proxy (`advanced-code-evaluators.mdx:8,62-66`).
- **Not verified:** whether the filter DSL has any stated limits against untrusted strings.

### Langfuse

- **Evaluator variable mapping is API data.** `PromptVariableMappingInput` = `variable`, `source` (enum: `input`, `output`, `metadata`, `tool_calls`, `expected_output`, `experiment_item_metadata`), optional `jsonPath` (`langfuse@5.3.0 api/evaluation_commons/types/prompt_variable_mapping_input.py:50-70`, `prompt_variable_mapping_source.py`).
- **JSONPath rules stated in the docstring:** "Must start with `$`", "Must be a syntactically valid JSONPath expression", "Malformed JSONPath expressions are also rejected", "Most useful with `source=metadata`". Example for tool calls: `$[*].name` (`prompt_variable_mapping_source.py` docstring).
- **Engine:** the SDK's `_utils/json_path.py` says the backend reads paths from jsonpath-plus' `JSONPath(..., resultType="all")` (docstring lines 1-10). The SDK itself implements only a restricted parser for normalized paths and "anything outside the grammar raises".
- **SDK-side evaluators** are Python callables receiving `input`, `output`, `expected_output`, `metadata` as keyword arguments (`experiment.py:707-719`).
- **Not verified:** server-side JSONPath engine options, allowed constructs, and any sandboxing; the server source is not in the wheel and langfuse.com docs were not read.

### Arize Phoenix

Phoenix has two relevant mechanisms, both with explicit untrusted-input handling.

- **Evaluator `path_mapping` (restricted JSONPath).** `InputMapping` has `literal_mapping: dict[str, Any]` and `path_mapping: dict[str, JSONPath]` where `JSONPath` is `Annotated[str, AfterValidator(validate_jsonpath)]` (`arize-phoenix@22.3.0 db/types/evaluators.py:255-258`). The module docstring lists supported syntax (optional `$`, dot and bracket notation, `[n]`, `[*]`, slices) and rejected syntax (`..` recursive descent, filter expressions, union/intersect, `where`/`wherenot`, `` `this` ``, bare `@`, numeric dot segments) with reasons (lines 1-105).
- **Enforcement:** regex pre-checks, a 1000-character cap (line 224), `jsonpath_ng` parse, then an AST node-type allowlist `Root, Child, Fields, Index, Slice, Wildcard` (lines 174-181, walker at ~190).
- **Application:** `apply_input_mapping` re-parses each path and calls `jsonpath.find(context)`; one match yields the value, several yield a list, zero raise `ValueError` (`server/api/evaluators.py:1066-1115`). Literal mappings override path mappings.
- **Span filter DSL (Python-expression syntax).** `SpanQuery().where(condition: str)` (`trace/dsl/query.py:455`) feeds `SpanFilter`, which parses with `ast.parse(mode="eval")`, validates node types and names (`_validate_expression`, `filter.py:3490`; `_validate_python_surface`, line 2872, with NFKC confusable-identifier rejection), translates the AST to SQLAlchemy column expressions, then `compile`s and `eval`s it with `{"__builtins__": {}, **_NAMES}` (lines ~1095, 1663-1670). The docstring states it "inherited the whole of Python's literal and operator surface" and that rules now restrict it to "exactly what a SQL backend can evaluate honestly" (lines 2872-2882). It supports quantifier and comprehension forms over element lists (`_validate_comprehensions`, line ~691).
- **Code evaluators** run through pluggable sandbox backends (`server/sandbox/`: docker, deno, wasm, e2b, modal, daytona, vercel, monty).

### OpenAI Evals and graders

- **Graders API (SDK types).** Graders reference data with double-brace notation: "`{{item.variable_name}}`. To reference the model's output, use the `sample` namespace (ie, `{{sample.output_text}}`)" (`openai` SDK `types/eval_create_params.py:48-50`). For standalone grader runs, the `output_json` variable "will be populated if the model sample is a valid JSON string", and `item` populates the `item` namespace (`types/fine_tuning/alpha/grader_run_params.py:18-33`). Grader types: `string_check` (ops `eq`/`ne`/`like`/`ilike`, `input` and `reference` "may include template strings"), `text_similarity`, `python` (field `source`: "The source code of the python script", optional `image_tag`), `score_model`, `label_model`, `multi` (`types/graders/*.py`).
- **Legacy `openai/evals`.** Model-graded templates fill `{key}` placeholders "from the data `input_outputs` or the additional `args`" (`docs/eval-templates.md:32-33`); the implementation is `template.format(**cur_keys)` (`evals/elsuite/utils.py:103-116`). Selection is by key name only.
- **Not verified:** nested-path or list semantics of `{{item.x.y}}` / `{{sample.output_json.x}}`, and any sandbox statement for the `python` grader. The guide (developers.openai.com) was not read; the SDK types carry no such statement.

### MLflow

- **Scorer arguments are fixed names.** A `@scorer` function takes a subset of `inputs`, `outputs`, `expectations`, `trace`, `session`; values derive from dataset columns, `predict_fn` output, or from the trace's root span when traces are the dataset (`mlflow-skinny@3.18.1 genai/scorers/base.py` `scorer` docstring, ~1716-1760).
- **Trace navigation:** `Trace.search_spans(span_type=, name=<str|regex>, span_id=)` returns matching spans (`entities/trace.py:146-176`).
- **JSONPath-like paths exist for the CLI.** `utils/jsonpath_utils.py` is a custom "lightweight subset" that is "NOT a complete JSONPath implementation" (line 19): dot paths, `*` over dict values or list items, backticks for dotted keys. Missing paths return an empty list. Used by `mlflow traces ... --extract-fields` (`cli/traces.py:363`).
- **Judge prompt variables** are `{{ inputs }}`, `{{ outputs }}`, `{{ expectations }}`, `{{ conversation }}`, `{{ trace }}` (`genai/judges/make_judge.py:134-138`). Substitution is a single-pass regex over an allowed variable list, so inserted text is never re-expanded (`judges/utils/prompt_utils.py:23-31`). No Jinja.
- **Serialization of custom scorers includes source run via `exec()`.** The code states reconstruction "must never run in the tracking server process" and the server keeps such scorers "as non-executing metadata" (`scorers/base.py:384-394`, `905-946`). Loading outside Databricks requires `MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS` (`base.py:921-930`).

### Braintrust

- **Scorers are Python callables** `(input, output, expected, **kwargs)`, or classes with `eval_async` (`braintrust@0.56.0 framework.py:262-290`). Selection of sub-values is the author's code.
- **CLI case filter:** `--filter path=regex`, where `path` is split on `.` and walked with `Mapping.get` / `getattr`; any `None` along the path returns False; the value is matched as a regex against the JSON-serialized leaf (`framework.py:1196-1225`).
- **Trace access for scorers:** `Trace.get_spans(span_type=, filters=SpanFilters, include_scorers=)` with `SpanFilters` keys `span_type`, `name`, `has_error`, `metadata` (partial dict matched at any depth), `duration` (`trace.py:31-47, 450-480`). Filters are converted to BTQL for server fallback (`trace.py:146-168`). `get_thread()` runs a server-side "preprocessor" function (`trace.py:480-490, 601-620`).
- **autoevals** renders judge prompts with `chevron` mustache (`autoevals@0.6.1 llm.py:57,241`), with HTML escaping disabled (line 73).
- **No stated sandboxing of selectors** found in the SDK. `sandbox.py` configures a Modal runtime for registered eval functions, not selectors.

## Cross-cutting observations (facts, no ranking)

- Declarative selectors with explicit untrusted-input handling were found in two places: Phoenix's `path_mapping` (restricted JSONPath, AST allowlist, 1000-char cap) and Phoenix's span filter DSL (AST-validated Python syntax compiled to SQL, `__builtins__` emptied). Langfuse accepts a validated JSONPath server-side (rules not verifiable here).
- Fixed fields or fixed argument names are the dominant mechanism in DeepEval, Ragas, LangSmith SDK evaluators, MLflow scorers, Braintrust scorers.
- Arbitrary code (JS, Python) is the escape hatch for derived values in promptfoo, Inspect, LangSmith, MLflow, Braintrust, OpenAI `python` grader. Of these, promptfoo explicitly says its safe mode is not a sandbox; LangSmith runs UI code evaluators in Pyodide/sandbox; MLflow refuses to execute stored scorer code in its server.
- Template engines seen: mustache (LangSmith, autoevals), `str.format` (Inspect, legacy OpenAI Evals), `{{ var }}` regex substitution (MLflow), `{{item.x}}` (OpenAI graders; engine not stated in the SDK).
- No framework surveyed uses JMESPath or Jinja for trace value selection in the sources read. Phoenix uses `jmespath` only in OAuth2 code (`server/oauth2.py`), unrelated to evals.

## Gaps

Not read (hosts blocked or not attempted): promptfoo.dev, developers.openai.com graders guide, langfuse.com docs and server source, mlflow.org docs, braintrust.dev docs and BTQL reference. Items marked **not verified** above depend on those.
