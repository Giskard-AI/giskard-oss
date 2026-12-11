---
ticket: tickets/01-survey-safe-selector-alternatives.md
date: 2026-12-11
method: primary sources only (PyPI JSON metadata, wheels/sdists read but never executed, upstream repos shallow-cloned and read, upstream READMEs/changelogs/specs)
---
# Survey: safe selector alternatives to sandboxed Jinja for reading a `Trace`

Question: which existing, maintained Python solutions could select values from a pydantic `Trace` more safely than a sandboxed Jinja expression? Facts only; no recommendation.

## Context facts from this repo

- `resolve()` calls `jsonpath_ng.parse(key)` (the core parser, not `jsonpath_ng.ext`) and runs `expression.find({"trace": trace.model_dump()})`. [R1: `libs/giskard-checks/src/giskard/checks/core/extraction.py` L1-16, L88-96]
- `Trace` is `class Trace[...](BaseModel, frozen=True)`. `last` is a `@computed_field @property`. [R2: `libs/giskard-checks/src/giskard/checks/core/interaction/trace.py` L13, L63-65]
- Locked versions: `jsonpath-ng 1.8.0`, `celine-regorus 0.9.1.post20260227075446`, `pydantic 2.13.4`. The venv is Python 3.13. `requires-python = ">=3.12"`. [R3: `uv.lock`, `libs/giskard-checks/pyproject.toml` L7-9, L31]
- The `regorus` extra is `celine-regorus>=0.9.1; sys_platform != 'win32' and (sys_platform != 'linux' or platform_machine != 'aarch64')`. [R3]
- `RegoPolicy` already evaluates Rego against the JSONPath-resolved (dumped) value of `target_key` (default `trace.last.outputs`). [R4: `libs/giskard-checks/src/giskard/checks/builtin/rego_policy.py` L96-175]

## Method notes and limits

- The GitHub global advisory database (`api.github.com/advisories`, `github.com/.../security/advisories`) and `api.osv.dev` were blocked by the proxy. Advisory coverage therefore rests on three sources:
  - PyPI's per-project `vulnerabilities` field, which was empty for every package checked [P-*].
  - Each repo's `SECURITY.md` and changelog, grepped for CVE/GHSA/ReDoS/vulnerability.
  - The upstream project's own security statements.
- "No advisory found" below means none surfaced in those sources. It does not prove none exists.
- Behaviour claims come from reading source. No downloaded code was executed.
- `jsonlogic.com` (the JSON Logic spec site) was blocked, so JSON Logic facts come from implementation sources.

## Comparison table

Legend: "dict only" means the library reads data through `dict.get`, `dict[...]` or `isinstance(x, dict)` checks. Pydantic models are not dicts, so they would need `model_dump()` or a Mapping wrapper.

| Criterion | JMESPath (`jmespath`) | CEL (`cel-python`) | JSONata (`jsonata-python`) | JSON Logic | `glom` | `jsonpath-ng` (+`ext`) | Rego via `celine-regorus` (regorus) | Plain attribute-path walker (hand-written) |
|---|---|---|---|---|---|---|---|---|
| Version / date checked | 1.1.0, 2026-01-22 [P-jmespath] | 0.5.0, 2026-01-31 [P-cel] | 0.7.2, 2026-11-13 [P-jsonata] | see JSON Logic sub-table | 25.12.0, 2025-12-29 [P-glom] | 1.17.0, 2026-12-01 [P-jpng]; repo locks 1.8.0 [R3] | celine-regorus 0.9.1.post20260227075446 (wheel of upstream regorus 0.9.1) [P-celine]; upstream is 0.15.0 [G-regorus-cl] | n/a |
| Turing-complete? | No user-defined functions, variables or loops in the grammar or function table. The fixed built-ins are listed in `functions.py` [S-jmes-fn]. This is my reading of the source; no spec statement was fetched. | No. The CEL spec says it "evaluates in linear time, is mutation free, and not Turing-complete" [W-cel-readme]. The language is "terminating" [W-cel-langdef]. | Yes. The README says "JSONata is Turing-complete, so it's possible to write expressions that loop forever or exhaust memory" [W-jsonata-readme]. | The JSON Logic rules in the implementations read have no user-defined functions or loops, only fixed operators plus `map`/`filter`/`reduce`/`all`/`some`/`none` [S-jl-qubit]. The reference JS README says "some people need to safely execute untrusted rules, some people need to change outside state" [W-jl-js]. | Specs are Python objects. They can embed arbitrary callables (`elif callable(spec): return spec(target)`) [S-glom-core L2373-2380]. A string spec is only a `.`-split path [S-glom-core L641-662]. | No `eval`/`exec` in `jsonpath_ng/*.py` outside the vendored PLY generator code [S-jpng grep]. Filters and arithmetic are interpreted by the library. I found no evidence of user-defined functions or loops. | Rego is a declarative query language. OPA docs say replacing a built-in "without causing recursion" is possible [W-opa-policy L2040]. Regorus detects "Compile-time recursion detected in rule call chain" [G-regorus rules.rs L348]. I did not find a Turing-completeness statement in the regorus README or docs. | Not applicable; defined by the author. |
| Sandbox model | No sandbox needed or provided. It is a pure interpreter. Only the 26 built-in functions plus host-supplied `custom_functions` run [S-jmes-fn, S-jmes-visitor L59-71]. No explicit expression length, depth or time limits found in source (only a parse-cache cap of 512 [S-jmes-parser L71-98]). | Default `InterpretedRunner` walks the AST [S-cel-init L154-166, L304]. The alternative `CompiledRunner` transpiles to Python text and calls `compile()` and `exec()` [S-cel-init L168-182, S-cel-eval L2965-3103]. `Environment()` calls `sys.setrecursionlimit(2500)` [S-cel-init L299]. No time or step limit found. Regexes use `google-re2` [S-cel-eval L83, L410-413]. | In-process interpreter. Optional guardrails: `timeout` (ms), `stack` (depth), `sequence` (length) [W-jsonata-readme]. The README says the timeout "can't interrupt a regex match in progress" and suggests a pluggable `regex_engine` (e.g. re2); default is stdlib `re` [S-jsonata-regex]. Has a built-in `$eval()` that evaluates a JSONata string (not Python) [S-jsonata-fn L2255]. | Pure-Python implementations are interpreters over fixed operator tables. `json-logic-qubit` includes a `method` operator that does `getattr(obj, name)` and calls it if callable [S-jl-qubit L290-312]. | None. Specs are Python. The `glom` CLI's `python-full` spec format `exec`s text, but that is CLI only [S-glom-cli L225-239]. | No sandbox needed. Interpreted AST. The ext `=~` operator and `sub()` run user-supplied patterns through stdlib `re` (`re.search`, `re.compile`) [S-jpng ext/filter.py L44, ext/string.py L29-52]. The older vendored-PLY pickle issue (CVE-2025-56005) concerned parser-table loading, not selector evaluation; the changelog says pickle support was removed from the vendored copy in 1.8.0 [G-jpng-changelog L610]. | The engine evaluates Rego policy text. Upstream has optional execution-time and memory limits (`ExecutionTimerConfig`, memory budget) [G-regorus-limits]. The 0.9.1 Python stub (`regorus.pyi`) exposes no timer or memory-limit method on `Engine` or `Rvm` [S-celine-pyi]. Upstream HEAD's Python binding exposes `set_policy_length_config` and a conversion nesting limit of 32 [G-regorus-py lib.rs L10, L451]. | Safety depends on the implementation. Reference point: Jinja's `SandboxedEnvironment.is_safe_attribute` rejects names starting with `_` and internal attributes [S-jinja-sandbox L248-255]. Pydantic's `BaseModel.__getattr__` serves private attributes and extras on top of normal attribute lookup [S-pydantic main.py L1020-1031]. |
| Security advisories found | None on PyPI [P-jmespath]. No SECURITY.md or advisory text in the repo [G-jmespath]. | None on PyPI [P-cel]. No SECURITY.md [G-cel]. | None on PyPI [P-jsonata]. No SECURITY.md [G-jsonata]. | None on PyPI for `json-logic`, `jsonlogic-rs` [P-jl]. | None on PyPI [P-glom]. `SECURITY.md` exists: only the latest version is supported; private reporting via GitHub [G-glom-sec]. | None on PyPI [P-jpng]. Changelog cites CVE-2025-56005 against the (formerly) bundled PLY pickle support, fixed in 1.8.0 [G-jpng-changelog L610]. | None on PyPI for `celine-regorus` [P-celine]. Upstream `SECURITY.md` is the standard Microsoft MSRC policy [G-regorus-sec]. | n/a |
| Reads properties / derived values on live objects? | No. `visit_field` is `value.get(name)` with `except AttributeError: return None`. `visit_index` requires `isinstance(value, list)` [S-jmes-visitor L134-139, L202-210]. A pydantic model has no `.get`, so it would need a dump or a Mapping wrapper. Computed values are not seen. | No. `member_dot` supports `NameContainer`, `MessageType`, `MapType`; anything else yields "does not support field selection" [S-cel-eval L2207-2290]. Python values go through `json_to_cel` conversion first (bool/int/float/str/None/list/tuple/dict/datetime/timedelta) [S-cel-adapter L104-144]. | No. `Functions.lookup` handles only `list` and `dict` inputs [S-jsonata-fn L2095-2114]. | `json-logic` (nadirizr) `var` handles `dict` and `list`/`tuple` only [S-jl-nadirizr L35-44]. `json-logic-qubit` `var` uses `data[key]` (needs `__getitem__`) but offers the separate `method` getattr operator [S-jl-qubit L686-710, L290-312]. `python-jsonlogic` `resolve_data` handles `dict` and `list` [S-jl-pjl resolving.py L163-193]. `jsonlogic-rs` takes JSON (`apply` / `apply_serialized`) [G-jlrs README]. | Yes, by default. The default registered `get` for any `object` is `getattr`, with `dict` using `operator.getitem` and `list`/`tuple` using index [S-glom-core L2051-2060, L2180]. A property or `@computed_field` is reachable like any attribute. I found no filtering of underscore or dunder names in path-string traversal [S-glom-core L1538-1600]. | No. `Fields.get_field_datum` does `datum.value.get(field, NOT_SET)` and returns `None` on `TypeError`/`AttributeError` [S-jpng jsonpath.py L759-775]. Needs a dumped dict (or Mapping). | No. `set_input(input: Any)` converts native Python containers (dict/list/str etc.) into a regorus `Value` copy; cyclic containers are rejected and nesting is capped at 32 in upstream HEAD [G-regorus-py lib.rs L10-70]. `eval_query`/`eval_rule` return converted values. `RegoPolicy` already feeds it dumped data [R4]. | Yes, by construction: `getattr` on the live model reaches fields, properties and `computed_field`s. Pydantic exposes `model_fields` and `model_computed_fields` for allow-listing [S-pydantic main.py L277-288]. |
| Filter support | `[?expr]` filter projections plus `map`, `sort_by`, `min_by`, `max_by` built-ins (function list [S-jmes-fn]; `visit_filter_projection` in [S-jmes-visitor]). | Macros `all`, `exists`, `exists_one`, `map`, `filter` plus `reduce` and `min` extension macros in this implementation [S-cel-eval L2322-2332, L2379]. | Predicates in path steps (`Account.Order[price > 10]`), plus lambdas and higher-order functions (JSONata language feature; the parser handles lambdas, `parser.py`). | `filter`, `map`, `reduce`, `all`, `some`, `none` in `json-logic-qubit` [S-jl-qubit L675-678]. `python-jsonlogic` 0.2.0 registers `map` but no `filter` [S-jl-pjl operators/__init__.py L43-56]. `json-logic` (nadirizr) has no `filter`/`map` [S-jl-nadirizr]. | Via `Check`, `Match`, `Or`, `Not` spec objects (`glom/matching.py`) or Python callables. These are Python objects, not strings. | Core `parse` (what `resolve()` uses) has no `[?...]` filter, only `where`/`wherenot`, union, intersect, slices [R1, S-jpng core]. `jsonpath_ng.ext.parse` adds `[?expr]` filters (`==`, `!=`, `<`, `>`, `<=`, `>=`, `=~`, `&&`, `\|\|`), arithmetic, `len`/`sorted` etc. [S-jpng ext/parser.py L67-79, ext/filter.py]. | Comprehensions, `some`, `every` and iteration over arrays in Rego (language feature; compiler under `src/languages/rego`). | Not provided unless the author writes it. |
| Selector round-trips as a string? | Yes. The expression is a plain string; `jmespath.compile(str)` raises `ParseError` on bad input. | Yes. The expression is a string; `Environment.compile()` parses it. | Yes, a string. | The rule is a JSON object, not a selector string. It serializes as JSON text (`jsonlogic-rs` accepts serialized strings via `apply_serialized` [G-jlrs README]). | Only dotted-path strings round-trip (`Path.from_text('a.b.c')` is the default for a string spec [S-glom-core L641-662]). Specs with `Check`, `Match`, `T` or callables are Python objects. Their `repr` is for debugging, and the only parser I found for them is the CLI `python`/`python-full` formats [S-glom-cli L150-240]. | Yes. The changelog says 1.8.0 fixed string serialization "to enforce roundtrip parsing consistency" [G-jpng-changelog L612]. Used today by `JSONPathStr` [R1]. | Policy text plus a rule path string (already how `RegoPolicy` works [R4]). | By design, a dotted/bracketed string. Not a library feature. |
| Dependencies (runtime) | None [P-jmespath]. | `google-re2` (>=1.1.20250722 on 3.13), `jmespath`, `lark`, `pendulum`, `pyyaml` [P-cel]. | None [P-jsonata]. | `json-logic`: none; `json-logic-qubit`: none; `python-jsonlogic`: `typing-extensions` (<3.13); `jsonlogic-rs`: native wheel [P-jl]. | `boltons`, `attrs`, `face` [P-glom]. | None in 1.17.0 (PLY vendored) [P-jpng, G-jpng-changelog L609-610]. | None; native `abi3` wheel (`cp310-abi3`, `manylinux_2_34_x86_64` and macOS wheels in the lock; none for Windows or Linux aarch64) [P-celine, R3]. | None. |
| Licence | MIT [P-jmespath] | Apache-2.0 (LICENSE file; README badge) [S-cel-lic] | Apache-2.0 [P-jsonata] | `json-logic` MIT; `json-logic-qubit` MIT; `python-jsonlogic` MIT; `jsonlogic-rs` MIT (classifier) [P-jl] | BSD-3-Clause [S-glom-lic] | Apache-2.0 [P-jpng] | MIT AND Apache-2.0 AND BSD-3-Clause (wheel) [P-celine]; upstream regorus is Microsoft, see its `LICENSE`. | n/a |
| Maintenance activity | Last commit 2026-01-22; releases 1.0.0 (2022-03), 1.0.1 (2022-06), 1.1.0 (2026-01), a 3.5-year gap [P-jmespath, G-jmespath]. | Last commit 2026-07-17; 0.2.0 (2025-02) to 0.5.0 (2026-01), Beta [P-cel, G-cel]. | Last commit 2026-12-04; 0.6.3 (2026-06) to 0.7.2 (2026-11), Beta [P-jsonata, G-jsonata]. | `json-logic` last release 2015 (0.7.0a0 in 2017); repo last commit 2017-03-31 [P-jl, G-jl-nadirizr]. `json-logic-qubit` last release 2018. `python-jsonlogic` 0.1.0 (2024-06) to 0.2.0 (2026-08), Beta. `jsonlogic-rs` 0.5.0 (2024-12); upstream last commit 2024-12-13 [G-jlrs]. | Last commit 2026-09-08; 24.11.0 (2024-11) then 25.12.0 (2025-12), Production/Stable [P-glom, G-glom]. | Last commit 2026-12-09; 1.17.0 on 2026-12-01 (1.9.1 to 1.17.0 between 2026-10-06 and 2026-12-01) [P-jpng, G-jpng-changelog]. | Upstream regorus last commit 2026-12-09, v0.15.0 2026-11-07 [G-regorus]. `celine-regorus` is a third-party packaging repo ("not the upstream source code"); the Python README upstream says the binding "is not yet available in PyPI" [P-celine, G-regorus-py README]. | n/a |
| Python 3.13 | Classifier 3.13 and 3.14 listed; `Requires-Python >=3.9` [P-jmespath]. | `Requires-Python >=3.10`; CI matrix includes 3.12 and 3.13; the `google-re2` pin exists because "3.13 needs at least this version" [P-cel, G-cel pyproject/ci]. | `Requires-Python >=3.10` on PyPI (repo HEAD says `>=3.11`); CI matrix 3.11-3.15; README: ISO 8601 date functions need 3.11+ [P-jsonata, G-jsonata]. | `json-logic` (nadirizr): source uses `tests.keys()[0]` and an unimported `reduce`, so it fails on Python 3 [S-jl-nadirizr L14, L35]. `json-logic-qubit`: classifiers stop at 3.7 [P-jl]. `python-jsonlogic`: 3.10-3.15 classifiers [P-jl]. `jsonlogic-rs`: `cp313` wheels on PyPI incl. manylinux x86_64/aarch64, macOS, musllinux [P-jl]. | Classifiers 3.7-3.14 [P-glom]. | `Requires-Python >=3.11`; classifiers 3.11-3.15; tox 3.11-3.15 [P-jpng, G-jpng]. The repo locks 1.8.0, so check its own marker. | `cp310-abi3` wheel (works on 3.13) [P-celine]. | n/a |

### JSON Logic implementation sub-table

JSON Logic is a spec with several independent Python implementations. Facts for each:

| Package | Latest | Pure Python | Notes |
|---|---|---|---|
| `json-logic` (nadirizr) | 0.6.3 (2015-12) [P-jl] | yes | 78-line file; Python 2 only (`tests.keys()[0]`, `reduce` not imported); `var` is dict/list only; no `map`/`filter`. [S-jl-nadirizr] |
| `json-logic-qubit` | 0.9.1 (2018-08) [P-jl] | yes | 985 lines; has `filter`/`map`/`reduce`/`all`; `method` operator does `getattr` plus call on any object in the data; custom dotted operators resolve with `getattr`. [S-jl-qubit L290-312, L825-850] |
| `python-jsonlogic` | 0.2.0 (2026-08-30) [P-jl] | yes | MIT; typechecks rules against a JSON Schema; reference parsers for dot and JSON-pointer notation; `var` resolves only dict/list; operators registered: `var`, `==`, `!=`, `if`, comparisons, arithmetic, `map` (no `filter`). [S-jl-pjl] |
| `jsonlogic-rs` | 0.5.0 (2024-12-13) [P-jl] | no (Rust binding) | `apply(rule_obj, data_obj)` and `apply_serialized(str, str)`; the README says it implements 100% of the standard operations plus `?:` [G-jlrs README]. |

## Source key

PyPI JSON metadata (`https://pypi.org/pypi/<name>/json`, fetched 2026-12-11):
- [P-jmespath] jmespath 1.1.0
- [P-cel] cel-python 0.5.0
- [P-jsonata] jsonata-python 0.7.2
- [P-glom] glom 25.12.0
- [P-jpng] jsonpath-ng 1.17.0
- [P-celine] celine-regorus 0.9.1.post20260227075446
- [P-jsonpath] python-jsonpath 2.4.0
- [P-jl] json-logic 0.6.3, json-logic-qubit 0.9.1, python-jsonlogic 0.2.0, jsonlogic-rs 0.5.0

Package source (downloaded wheels/sdists, read only), with file and line references as cited above:
- [S-jmes-visitor]: `jmespath/visitor.py`
- [S-jmes-fn]: `jmespath/functions.py`
- [S-jmes-parser]: `jmespath/parser.py`
- [S-cel-init]: `celpy/__init__.py`
- [S-cel-eval]: `celpy/evaluation.py`
- [S-cel-adapter]: `celpy/adapter.py`
- [S-cel-lic]: `cel_python-0.5.0.dist-info/licenses/LICENSE`
- [S-jsonata-fn]: `jsonata/functions.py`
- [S-jsonata-regex]: `jsonata/regex_engine.py`
- [S-glom-core]: `glom/core.py`
- [S-glom-cli]: `glom/cli.py`
- [S-glom-lic]: `glom-25.12.0.dist-info/licenses/LICENSE`
- [S-jpng]: `jsonpath_ng/` including `jsonpath.py`, `ext/filter.py`, `ext/parser.py`, `ext/string.py`
- [S-celine-pyi]: `regorus/regorus.pyi`
- [S-jl-nadirizr]: `json_logic/__init__.py` from `json-logic`
- [S-jl-qubit]: `json_logic/__init__.py` from `json-logic-qubit`
- [S-jl-pjl]: `jsonlogic/` from `python-jsonlogic`
- [S-jinja-sandbox]: `jinja2/sandbox.py`, as installed in this environment
- [S-pydantic]: `pydantic/main.py`, as installed in the repo `.venv`

Upstream repositories (shallow clones read, plus raw files):
- [G-jmespath] `jmespath/jmespath.py`
- [G-cel] `cloud-custodian/cel-python`
- [G-jsonata] `rayokota/jsonata-python`
- [G-glom] `mahmoud/glom`, [G-glom-sec] `SECURITY.md`
- [G-jpng] `jsonpath-ng/jsonpath-ng`, [G-jpng-changelog] `CHANGELOG.rst`
- [G-regorus] `microsoft/regorus`: `README.md`, `CHANGELOG.md`, `SECURITY.md` [G-regorus-sec], `docs/limits/*.md` [G-regorus-limits], `bindings/python/src/lib.rs` and `README.md` [G-regorus-py], `src/languages/rego/compiler/rules.rs`
- [G-regorus-cl] `microsoft/regorus` `CHANGELOG.md` (v0.15.0, 2026-11-07)
- [G-jl-nadirizr] `nadirizr/json-logic-py`
- [G-jlrs] `bestowinc/json-logic-rs`

Specs and docs:
- [W-cel-readme] `https://raw.githubusercontent.com/google/cel-spec/master/README.md` L17
- [W-cel-langdef] `https://raw.githubusercontent.com/google/cel-spec/master/doc/langdef.md` L8-20
- [W-jsonata-readme] `https://raw.githubusercontent.com/rayokota/jsonata-python/master/README.md`, "Guardrails" section
- [W-jl-js] `https://raw.githubusercontent.com/jwadhams/json-logic-js/master/README.md` L125
- [W-opa-policy] `https://raw.githubusercontent.com/open-policy-agent/opa/main/docs/docs/policy-language.md` L2040

Repo-local:
- [R1] `libs/giskard-checks/src/giskard/checks/core/extraction.py`
- [R2] `libs/giskard-checks/src/giskard/checks/core/interaction/trace.py`
- [R3] `uv.lock` and `libs/giskard-checks/pyproject.toml`
- [R4] `libs/giskard-checks/src/giskard/checks/builtin/rego_policy.py`

## Additional candidate surfaced during the survey (not in the ticket's list)

`python-jsonpath` 2.4.0 (MIT, released 2026-12-11, `Requires-Python >=3.8`, no required dependencies, `regex` optional) [P-jsonpath]:
- It follows RFC 9535 and runs the JSONPath compliance test suite (package description, `python_jsonpath-2.4.0.dist-info/METADATA` L36).
- `Environment.getitem(obj, key)` is an overridable hook that defaults to `operator.getitem` (`obj[key]`) (`jsonpath/env.py` L555-565).
- `max_recursion_depth = 100` is a class-level default (`jsonpath/env.py` L119, L144).
- Filter function extensions `match`/`search` use `regex` when installed, otherwise stdlib `re` (`function_extensions/_pattern.py`).
- Source: `jsonpath/env.py` in the `python-jsonpath` 2.4.0 wheel; repo `jg-rp/python-jsonpath`, last commit 2026-12-11.
- PyPI metadata `vulnerabilities` field: empty.
