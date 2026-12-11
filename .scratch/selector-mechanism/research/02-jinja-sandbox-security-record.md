# 02: Jinja sandbox security record and residual risk of `_StrictEnvironment` (PR #3045)

Ticket: `tickets/02-jinja-sandbox-security-record.md`. Facts only, no recommendation.

Labels used below: **[Documented]** = stated by a primary source (Jinja docs, changelog, source, tests, commit history). **[Observed]** = I ran a local throwaway check (Jinja 3.1.6, pydantic 2.13.5, PR file copied with `Trace` stubbed by a plain pydantic model; no network targets). **[Analysis]** = my reading of the PR code. **[Unverified]** = recalled from memory, not confirmed in a primary source this session.

## Sources and access limits

- Jinja source, `CHANGES.rst`, `docs/sandbox.rst`, `tests/test_security.py`, `git log` from a local clone of `pallets/jinja` (HEAD `5ef70112`, 2025-06-14, newest tag 3.1.6).
- PR code and tests fetched from `Giskard-AI/giskard-oss@feature/trace-expressions` (`expressions.py`, 159 lines; `tests/core/test_expression_sandbox.py`, 171 lines). The checks lib pulls `jinja2` via `giskard-agents` (`jinja2>=3.1.6,<4`); `uv.lock` on the branch pins 3.1.6.
- **Not reachable this session**: GitHub security advisory pages and `repos/pallets/jinja/security-advisories` (403, session bound to its repos), NVD, OSV. So advisory text, severities and CVE-ID mappings could not be read from the advisory records. GHSA IDs below come from the Jinja changelog (primary); CVE IDs are marked [Unverified].

## Part 1. Sandbox track record

### What Jinja says the sandbox is [Documented, `docs/sandbox.rst`]

- It "can be used to render untrusted templates"; attribute access, method calls, operators, mutation and string formatting "can be intercepted and prohibited".
- "The sandbox alone is not a solution for perfect security."
- Templates can raise errors at compile or render time; callers must catch them.
- "It is possible to construct a relatively small template that renders to a very large amount of output, which could correspond to a high use of CPU or memory. You should run your application with limits on resources such as CPU and memory to mitigate this."
- Advice: pass only relevant data, avoid objects with side-effecting methods, override `is_safe_attribute`, use `@unsafe`, use `ImmutableSandboxedEnvironment` to block mutation.
- Operators are emitted directly by the compiler, so they are not interceptable via `call`; `intercepted_binops` / `call_binop` exist for that (`+ - * / // ** %`).

### Sandbox-relevant changelog / advisory history [Documented, `CHANGES.rst` and git history]

| Version / date | Class | Entry |
|---|---|---|
| 2.7.2 / 2.7.3 (2014) | Not sandbox: filesystem bytecode cache | "Security issue" entries about the cache folder (commits `acb672b6`, `964c61ce` "Fix CVE-2014-0012"). The commit message names CVE-2014-0012. |
| 2.8.1 (2016-12-29) | Format-string escape | "SECURITY: if the sandbox mode is used format expressions are now sandboxed with the same rules as in Jinja. This solves various information leakage problems that can occur with format strings." (`str.format` could reach attributes the sandbox blocks, e.g. `"{0.__class__}"`.) |
| 2.10.1 (2019-04-06) | Format-string escape | "`SandboxedEnvironment` securely handles `str.format_map` in order to prevent code execution through untrusted format strings. The sandbox already handled `str.format`." |
| 2.11.3 (2021-01-31) | ReDoS (not sandbox) | `urlize` "Improve the speed ... by reducing regex backtracking." |
| 3.1.3 (2024-01-10) | Not sandbox: HTML attribute injection | `xmlattr` rejects keys with spaces. GHSA-h5c8-rqwp-cp95. |
| 3.1.4 (2024-05-05) | Not sandbox | `xmlattr` rejects `/`, `>`, `=` in keys. GHSA-h75v-3vvj-5mfj. Changelog: user input must never be used as keys to this filter. |
| 3.1.5 (2024-12-21) | Sandbox escape | "The sandboxed environment handles indirect calls to `str.format`, such as by passing a stored reference to a filter that calls its argument." GHSA-q2x7-8rv6-6q7h. Fix: `wrap_str_format` moved from `call` to attribute access (commit `91a972f5`). Regression test `test_indirect_call` uses `namespace(run="{0.__call__.__builtins__[__import__]}".format)` piped into a custom filter that calls its argument. |
| 3.1.5 | Not sandbox | Template name escaped before formatting into error messages, f-string syntax in names. GHSA-gmj6-6f8f-6699. |
| 3.1.5 | Hardening | Sandbox disallows `clear` and `pop` on known mutable sequence types (issue 2032; commit `91e35211`). |
| 3.1.6 (2025-03-05) | Sandbox escape | "The `\|attr` filter does not bypass the environment's attribute lookup, allowing the sandbox to apply its checks." GHSA-cpwx-vrp4-4pq7. Fix commit `065334d1` makes `do_attr` call `env.getattr`. Test `test_attr_filter`: `"{0.__call__.__builtins__[__import__]}" \| attr("format")(not_here)`. |
| 3.2.0 (unreleased on main) | None sandbox-related | Packaging and Python-version changes only. |

CVE IDs for the GHSAs above, from memory only [Unverified]: CVE-2016-10745 (format, 2.8.1), CVE-2019-10906 (format_map, 2.10.1), CVE-2020-28493 (urlize ReDoS, 2.11.3), CVE-2024-22195 (xmlattr spaces), CVE-2024-34064 (xmlattr chars), CVE-2024-56326 (indirect str.format), CVE-2024-56201 (template name), CVE-2025-27516 (`|attr`). Confirm against GHSA/NVD before citing.

### Escape classes visible in the record [Documented facts; grouping is mine]

1. **`str.format` / `str.format_map`**: format-spec mini-language does its own attribute/index traversal outside the compiled-template attribute checks. Fixed three times in different forms: direct call (2.8.1), `format_map` (2.10.1), indirect reference passed to a callee that is not `env.call` (3.1.5).
2. **A filter or helper that reaches attributes without going through `env.getattr`**: `|attr` (3.1.6). Filters are invoked by compiled code directly, not through `SandboxedEnvironment.call`.
3. **Operators that the compiler emits natively**: not an escape, but resource-control only works when listed in `intercepted_binops` (docs).
4. **Non-render surfaces** (bytecode cache, template names, `xmlattr`): out of reach for an expression-only use.
5. Resource exhaustion is a documented non-goal ("relatively small template ... very large amount of output"). `urlize` ReDoS (2.11.3) is the only DoS fix in the changelog. No sandbox CVE for a memory or CPU blow-up is recorded in the changelog.

Pattern in the record [Analysis]: each code-execution-class fix was an attribute-reach path that bypassed `is_safe_attribute`, not a flaw in the `__`/underscore rule itself.

Default sandbox policy [Documented, `sandbox.py`]: `is_safe_attribute` rejects names starting with `_` and internal attributes of functions, methods, code, frames, tracebacks, generators, coroutines; `is_safe_callable` allows everything unless `unsafe_callable` / `alters_data` is set; `range` global capped at `MAX_RANGE = 100000`.

## Part 2. What `_StrictEnvironment` does [Analysis of PR code, `core/expressions.py`]

- Subclasses `SandboxedEnvironment` with `ChainableUndefined`; uses `compile_expression` only, so statements (`{% %}`), macros, includes and loops are not parseable. Variable available: `trace`.
- `is_safe_callable` returns `False` for everything, so no call node can succeed (`foo()`, `x.method()`).
- `is_safe_attribute` additionally rejects values that are callables, classes or modules, and on pydantic `BaseModel` instances allows only declared fields, computed fields, extras and user-defined `property`/`cached_property` (so `model_dump`, `model_fields`, etc. are out).
- `evaluate()` rejects module/callable results; wraps `SecurityError` and any other exception into `ExpressionError`.
- Size caps (not a DoS boundary, per the class docstring): `*` (str/bytes/list/tuple), `**` (int bit-length), `%` (digits in left string, then post-check), `+`, result length via `_check_size` (1,000,000 chars, 100,000 items); source length 1000; compile cache `lru_cache(4096)`.
- Tests cover: permissive global policy not loosening the sandbox, `__class__`, `model_dump`, `.append`/`.clear`, callable and module results, undefined, size caps for `*`/`**`/`%`/`+`, deep nesting, custom trace properties. No test uses a filter, `~`, or `format` filter.

## Part 3. Residual risks if selectors are untrusted

### 3a. Code execution

- **Known escape classes against this config** [Analysis, confirmed Observed on 3.1.6]: `"{0.__class__}".format` is returned by `getattr` as a wrapper but evaluation then fails as "is a callable"; `'x'|attr('__class__')` and `trace.last.__class__` raise `SecurityError`; `range(5)` and `''.join` are blocked; `lipsum` blocked as a callable result. `{% set %}`/`namespace` indirect-call tricks are not expressible in a bare expression and calls are blocked in any case.
- **Filters are not subject to `is_safe_callable`** [Documented: sandbox `call` is not used for filters, see the 3.1.6 `|attr` fix; Analysis]. Built-in filters that take attribute names (`map(attribute=)`, `sort(attribute=)`, `groupby`, `sum(attribute=)`, `selectattr`, `rejectattr`) go through `make_attrgetter` / `environment.getitem` (I did not audit every filter; this was not tested here). Exposure to future filter-level bypasses of the `|attr` kind is the same as for any sandboxed Jinja user; the PR pins only `>=3.1.6,<4`.
- No code-execution escape found by probing the cases above. Absence of a found escape is not a proof; the record in Part 1 shows five sandbox-escape fixes over 2016 to 2025.

### 3b. Data reach outside the trace

- **Scope is the live object graph reachable from `trace`**, not the dumped JSON [Analysis]. Observed: for a non-pydantic object stored in `Interaction.metadata`, `trace.last.metadata['o'].client.api_key` returned the secret string, `.public` was readable, `.__dict__` and method access were blocked. For `BaseModel` objects only fields/computed/extras/own properties pass; for any other type, every public (no leading underscore), non-callable attribute passes `_StrictEnvironment.is_safe_attribute` (the model-data check only applies when `obj` is a `BaseModel`).
- So reach = everything in `inputs`, `outputs`, `metadata`, tool-call payloads, custom Trace subclass properties, plus public non-callable attributes of any object stored in them. Anything the trace author put in (including credentials in metadata) is readable; selector results then flow into check results/`details`. Whether results are shown to the selector author depends on Hub/product code, not examined.
- Properties on custom trace subclasses execute on access (the PR's own test `test_raising_property_is_an_expression_error`); property side effects run under untrusted selector control [Analysis].
- Not reachable [Observed]: process environment, filesystem, imports, `trace.model_dump()`, `model_fields`, dunder attributes, Jinja `environment`/`self` (not in the expression context).
- The PR's mutation block: `.append`/`.clear` blocked because methods are callables; `|attr`/`getitem` cannot call. Mutation via `ChainableUndefined` n/a.
- Error messages embed `str(e)` of the underlying exception and the offending source, so reflected values in exceptions are visible to whoever sees `ExpressionError` [Analysis, not tested].

### 3c. Denial of service

The PR states "not a DoS boundary" and gives the examples `center`, `join`, format widths, big integers [Documented in PR docstring]. Local measurements [Observed; Jinja 3.1.6, 1,000-char cap respected in all]:

| Expression (abridged) | Result |
|---|---|
| `'a'\|center(100000000)` | 100 MB string, 1.4 s, no cap (filter, not `*`) |
| `'%0100000000d'\|format(1)` | 100 MB string, 1.2 s, no cap (the `format` filter does `%` internally, bypassing `call_binop`); the operator form `'%0100000000d' % 1` is blocked |
| `'%*d' % (100000000, 1)` | width comes from the args tuple, so the pre-check regex passes; blocked only by the post-hoc `_check_size`, after the 100 MB string was allocated (0.06 s). A larger width would allocate that much before the check. |
| `([s]*100)\|join('')` with `s` a 1,000,000-char string from the trace | 100 MB result; `[x]*100000` is within the list cap (shared refs), so the join amplification at cap values is ~1e11 chars; I ran only the 100x case |
| `s ~ s ~ s ~ s` | `~` is not intercepted, no cap on concatenation; bounded by input size times term count |
| `(3 ** 4000000) % 7` | allowed by the bit cap (2 bits x 4e6 = 8e6), 0.69 s for one power |
| `(3**4000000) * (3**4000000) * (3**4000000) * (3**4000000) % 7` | 13.8 s CPU in a 75-character expression; `*` on ints is only capped when the other operand is a sequence, and `_check_size` ignores ints |
| `(3**4000000)//5` / string conversion | `ValueError` from CPython's 4300-digit int-to-str limit (an unrelated interpreter guard) |
| `'x'\|urlize`/`striptags`/`wordwrap`/`title`/`indent` on 1 MB crafted inputs | each under 1.1 s; no catastrophic backtracking seen on the inputs I tried (not exhaustive) |
| nesting depth over ~100 parens / unary chain / list nesting | `RecursionError`, reported as `ValueError` at validation and `ExpressionError` at evaluation; handled |

- **Constant folding runs filters at compile time** [Documented in `nodes.py`: `BinExpr.as_const` refuses folding for intercepted operators when `sandboxed`; `_FilterTestCommon.as_const` has no sandbox check; Observed]: `_validate_source("'a'|center(100000000)")` took 1.1 s and `'%0100000000d'|format(1)` 1.3 s during validation, i.e. at model construction, without any `evaluate`. So literal-only filter DoS triggers when a selector string is merely parsed/validated, before any trace exists.
- No timeout or interruption: `evaluate` is synchronous in-process (PR docstring: "an evaluation cannot be interrupted"). On an asyncio caller this blocks the event loop for the duration [Analysis].
- Jinja's own documentation places resource limits (CPU, memory) on the host application, not the sandbox.
- Compile cache `lru_cache(maxsize=4096)` holds compiled code for up to 4,096 distinct sources at up to 1,000 chars each [Analysis]; no memory measurement taken.

### Summary of gaps between PR tests and the observed paths [Analysis]

Tests assert caps for `*`, `**`, `%`, `+` and blocked attributes; there is no test for filter-based amplification (`center`, `format`, `join`, `indent`), `~`, `%` with `*` widths, int-by-int multiplication, or compile-time folding of filters.

## 10-line summary

1. Jinja docs say the sandbox renders untrusted templates but is "not a solution for perfect security" and leaves CPU/memory limits to the host.
2. Sandbox-escape fixes in the changelog: format (2.8.1), format_map (2.10.1), indirect `str.format` (3.1.5, GHSA-q2x7-8rv6-6q7h), `|attr` (3.1.6, GHSA-cpwx-vrp4-4pq7).
3. Common root cause: a path that reaches attributes without going through `is_safe_attribute` (format mini-language, filters called outside `env.call`).
4. Other advisories (xmlattr, template-name, bytecode cache) are non-sandbox surfaces; the only DoS fix recorded is `urlize` regex backtracking (2.11.3).
5. CVE IDs and advisory text could not be read (GitHub advisories, NVD, OSV blocked); GHSA IDs are from the changelog, CVE IDs are marked unverified.
6. PR pins Jinja `>=3.1.6` (lock: 3.1.6), so all known escapes above are fixed; probing `__class__`, `.format`, `|attr`, `range`, `.join` found nothing executable.
7. `_StrictEnvironment` blocks all calls and non-data attributes, but filters still run and are outside `is_safe_callable`.
8. Data reach is the live object graph: any public non-callable attribute of non-pydantic objects in the trace is readable (a stored client's `api_key` was returned); custom-trace properties execute on access.
9. DoS is open: `|center`, `|format`, `join` amplification, `%*d` (allocates before the post-check), bigint chains (13.8 s from 75 chars), and no timeout; the PR admits "not a DoS boundary".
10. Filters on literals are constant-folded at compile time, so a 1.1 s `center` payload costs time during validation/model construction, before any evaluation.
