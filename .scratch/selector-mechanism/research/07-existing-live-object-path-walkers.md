---
ticket: tickets/07-existing-live-object-path-walkers.md
date: 2026-12-11
method: primary sources only (PyPI JSON metadata, sdists read but never executed, upstream repos shallow-cloned for last-commit dates). Behaviour claims come from source reading, plus a few tiny throwaway checks run in an isolated venv (wheels only, Python 3.13.18, pydantic 2.14) on a toy model. Those checks are labelled "[run]".
---
# Existing live-object path walkers (string path, wildcards, no code execution)

Question: does a maintained Python library already provide a safe string-path walker over live objects (pydantic models, properties, dicts, lists) with list wildcards, and ideally simple filters, without executing code? Facts only; no recommendation. Findings 01 (glom/JMESPath/CEL/JSONata/jsonpath-ng/Rego/JSON Logic) are not repeated except where a new fact corrects or extends them.

## Bottom line (facts)

- **No library found that does all of these at once:** reads live pydantic properties, blocks underscore/dunder names, supports list wildcards and filters from a plain string, and round-trips as a string. Details per library follow.
- **Closest by capability: `glom`** (string path `msgs.*.content`, `**`, reads properties via `getattr`, no underscore filter, no string filters). [run] and source confirmed.
- **Closest by safety on live objects: `pydash.get`** (blocks dunder-bounded names such as `__class__`, allows single-underscore names, no wildcards, no filters).
- **Wildcards plus filters work from a string only when the data is a dict/list copy or a wrapper**: JMESPath, `jsonpath-ng`, and `python-jsonpath` all run over a duck-typed lazy wrapper in my [run] checks, so the allow-list/underscore policy would live in the wrapper, not the library.
- Correction to survey 01: glom's string path **does** support `*` and `**` wildcards (glom >= 23.1). 01 only said "a string spec is only a `.`-split path".

## Test model used for the [run] checks

`Trace`-like pydantic model: `msgs: list[Msg]`, `meta: dict`, a `@computed_field @property last -> Msg`, a plain `@property upper` on `Msg`, a `PrivateAttr _secret`, and a `@property _hidden` on the root. Scripts are in `/tmp/claude-0/s/368806538802/scratchpad/t07/` (scratchpad, not committed).

## Comparison table

| | glom | pydash | dpath | jsonpointer | python-box | objectpath | python-benedict | `operator.attrgetter` | JMESPath / jsonpath-ng / python-jsonpath over a wrapper |
|---|---|---|---|---|---|---|---|---|---|
| Version, newest release | 25.12.0 (2025-12-29) [P] | 8.1.0 (2026-08-29) [P] | 2.2.0 (2024-06-12) [P] | 3.12 (2026-11-11) [P] | 8.1.0 (2026-12-04) [P] | 0.6.1 (2018-11-27) [P] | 0.41.0 (2026-11-28) [P] | stdlib | jmespath 1.1.0 (2026-01-22); jsonpath-ng 1.17.0 (2026-12-01); python-jsonpath 2.4.0 (2026-12-11) [P] |
| Last upstream commit (shallow clone) | 2026-09-08 | 2026-12-07 (`dgilland/pydash`) | 2026-10-15 (`dpath-maintainers/dpath-python`) | 2026-11-28 | 2026-12-03 (`cdgriffith/Box`) | 2022-10-14 | 2026-11-28 | n/a | per survey 01 (jsonpath-ng 2026-12-09, python-jsonpath 2026-12-11) |
| Reads properties on live objects? | Yes. Default `get` for `object` is `getattr` [S-glom core.py L2051-2060, L1578-1584]. [run] `last.upper` (a `@property`) and `last` (a `computed_field`) both resolve. | Yes. `base_get` uses `getattr` for non-Mapping/Sequence objects after trying `obj[key]` [S-pydash helpers.py L145-215]. [run] `last.upper` resolves. | No. Walks with `node.items()` or `len()`/index; anything else is an empty node [S-dpath segments.py L10-31, L84-100]. [run] `dpath.values({"m": Model}, "m/a")` returned `[]`. | No. Accepts `Mapping`, `Sequence`, or objects with `__getitem__` only [S-jsonpointer jsonpointer.py L285-314]. [run] a pydantic model raises `JsonPointerException`. | No for live objects. Data is copied into `Box`/`BoxList` (dict/list/tuple only); a model value stays as a leaf. [run] `Box({"m": Model}).m.p` works only because `.m` is the plain object and attribute access is ordinary Python, not a path string. | Partly. Root must be `dict` or a native iter type (`setData` checks `type(obj) in ITER_TYPES + [dict]`). Below the root, a failed `.get` falls through to `obj.__getattribute__(attr)` (`default_getter`, overridable via `cfg["object_getter"]`) [S-objectpath interpreter.py L35-61, L338-348]. [run] `$.m.a` on a model inside a dict returned `1`. | No. `dict` subclass; keypaths walk `Mapping`/`list`/`tuple` [S-benedict core/match.py, flatten.py]. [run] `bd["m.p"]` and `bd["m.a"]` on a model value raised `KeyError`. | Yes, by definition (`getattr` chain). | Not by the library. Each needs a wrapper exposing `.get(name)` (JMESPath, jsonpath-ng core) or `Mapping`/`Sequence` (python-jsonpath). See wrapper section. |
| Underscore / dunder handling | **None.** Path strings are split on `.` and passed to `getattr` unfiltered. [run] `_hidden`, `last._secret`, `last.__class__.__name__`, `last.model_dump`, `last.model_fields` all resolved. The `T` helper object blocks `T.__x` (dunder prefix) at construction, but that is a Python-spec feature, not the string path [S-glom core.py L1429-1433]. | **Blocks keys that both start and end with `__`** (`RESTRICTED_KEY_MARKER = "__"`): raises `KeyError` "access to restricted key" [S-pydash helpers.py L30, L222-231]. Single-underscore names are allowed. [run] `last.__class__` raised; `_hidden`, `last._secret`, `last.model_dump` resolved. The check runs only on the `getattr` fallback, after `obj[key]` fails. | n/a (no attribute access). | n/a | `__getattr__` falls back to `object.__getattribute__`, so any Box attribute (methods, `__class__`) is reachable by attribute; for `default_box` it refuses to default names that start and end with `_` [S-box box.py L828-845]. Path strings (`box_dots`) go through `__getitem__`, not `getattr`. | **None.** `$.m.__class__` [run] returned the class. | `keyattr` `__getattr__` raises `AttributeError` for missing keys that start with `_` [S-benedict keyattr_dict.py L39-51]; keypaths are key lookups, not attribute lookups. | **None.** [run] `__class__`, `_hidden`, `_secret` all resolve. The path string is split on `.` and each segment is a name; `attrgetter` cannot index (`msgs.0.role` raises `AttributeError`). | Policy lives in the wrapper. In [run] with `MV.get` returning `None` for names starting with `_`, JMESPath returned `None` for `_hidden` and `last._secret`. |
| List wildcards in a string | Yes. `*` (one level) and `**` (recursive) in dotted strings (`PATH_STAR = True`; `Path.from_text` maps `*`/`**` to `T.__star__()`/`__starstar__()`) [S-glom core.py L49, L641-662, L1675-1697]. `*` enumerates keys via `dict.keys` or the object's `__dict__.keys()` (`_ObjStyleKeys`) and iterates lists/tuples. [run] `msgs.*.content` -> `['x','y']`; `msgs.*.upper` -> `['X','Y']`; `msgs.**` returned the list, then every nested item. Because `*` on an object uses `__dict__`, a pydantic model enumerates stored fields only, not properties. | No. Indices only (`msgs[0].role`, `msgs.0.role`). [run] `msgs.*.role` returned the default. `pluck`/`map_` take a path applied per item, not a wildcard string [S-pydash collections.py L1297]. | Yes, glob-style per segment via `fnmatchcase` (`*`, `?`, `[...]`) and one `**` per glob; separator `/` [S-dpath segments.py L172-225]. Dict/list data only. | No. RFC 6901 only (plus `-` for end-of-list). | `box_dots` handles `a.b` and `[0]` indexing; no wildcard. | Yes: `$.l.x` (array projection, [run] `[1, 2]`), `$..x` (descendant, [run] `[1, 2]`). `$.l[*].x` is a syntax error [run]. | `benedict.match("l[*].x")` returns values whose keypath matches a wildcard/regex [run] `[1, 2]`; plain keypaths have no wildcard [S-benedict dicts/__init__.py L256-264]. | No. | Yes in all three: JMESPath `msgs[*].upper`, jsonpath-ng `msgs[*].upper`, python-jsonpath `$.msgs[*].upper` [run, over wrappers]. |
| Filters in a string | No. Filtering needs `Check`/`Match`/callables (Python objects) [survey 01]. | No. Predicate form exists only as Python callables/dicts (`find`, `filter_`). | `afilter` is a Python callable (`Filter = Callable[[Any], bool]`) [S-dpath types.py L50]; no expression filters. | No. | No. | Yes: `$.l[@.x>1]` [run] -> `[{'x': 2}]`. Language has arithmetic, regex, string concatenation and time functions [S-objectpath interpreter.py]. | `benedict.filter(callable)` is a Python callable; the string form is regex-on-keypath only. | No. | Yes: JMESPath `msgs[?role=='a'].content` [run] `['x']`; jsonpath-ng `ext` `msgs[?role=='a'].content` [run] `['x']`; python-jsonpath `$.msgs[?@.role=='a'].content` [run] `['x']`. Core `jsonpath_ng.parse` (used by `resolve()` today) has no `[?]`. |
| Executes code from the string? | No. Strings are only `.`-split into path segments. (Spec objects can hold callables; the string route cannot.) | No. | No. `afilter` is caller-provided Python. | No. | No for `box_dots`. | The expression is parsed by its own interpreter (`compile` is the library's own parser, not `eval`). `grep` for `eval(`/`exec(` in the package found none; `getattr`-style lookup is via `__getattribute__` [S-objectpath interpreter.py L55]. | No. | No. | No (interpreted AST). |
| String round-trip | `Path.from_text('a.b.c')` is the default for a string spec; `Path` -> text via `repr` is for debugging [S-glom core.py L641-662]. | Path is a `.`-delimited string with `\.` escape and `[n]`; `to_path`/`to_path_tokens` parse it [S-pydash utilities.py L75, L1361-1470]. No documented path-to-string serialiser found. | Yes (`/`-separated string or list; separator configurable). | Yes: `JsonPointer.path` and `from_parts` give the string form. | Yes, for `box_dots` paths. | The expression is a string; compiled form is not serialised. | Keypath strings with configurable separator; `keypath_separator` can be disabled. | A plain dotted string; round-trip by `.join`. | JMESPath/JSONPath expressions are strings (see survey 01). |
| Runtime dependencies | `boltons`, `attrs`, `face` | `typing-extensions` | none | none | none (extras only) | none | `python-slugify`, `typing_extensions` (core); many extras | none | jmespath: none; jsonpath-ng: none; python-jsonpath: none (`regex` optional) |
| Licence | BSD-3-Clause (classifier) | MIT | MIT | BSD-3-Clause | MIT | MIT | MIT | PSF | MIT; Apache-2.0; MIT |
| Python 3.13 | Classifiers 3.10-3.14 | `>=3.10`; classifiers 3.10-3.14 | `>=3.7`; classifiers stop at 3.12 | `>=3.10`; 3.10-3.15 | `>=3.11`; 3.11-3.15 | No classifiers beyond generic `Python`. Source emits `SyntaxWarning` (`is` with int/str literals) when imported on 3.13 [run]; 0.6.1 is Python 2/3 era (`unicode` branches in source). | `>=3.11`; 3.11-3.15 | stdlib | jmespath 3.9+, jsonpath-ng 3.11+, python-jsonpath 3.8+ (all list 3.13) |
| Maintenance | Release gap 2024-11 to 2025-12; commits to 2026-09 | Active (release 2026-08, commit 2026-12) | Release 2024-06; repo commit 2026-10 | Active (several releases Nov 2026) | Very active (8.0.0 to 8.1.0 in Nov-Dec 2026) | Dormant: last release 2018, last commit 2022 | Active | stdlib | see survey 01 |
| PyPI advisories | none | none | none | none | none | none | none | n/a | none |

Sources: [P] = PyPI JSON metadata (`https://pypi.org/pypi/<name>/json`, fetched 2026-12-11); [S-x] = sdist source read from `/tmp/claude-0/s/368806538802/scratchpad/dl07/<pkg>/src/`; last-commit dates from `git clone --depth 1` of `mahmoud/glom`, `dgilland/pydash`, `dpath-maintainers/dpath-python`, `stefankoegl/python-json-pointer`, `cdgriffith/Box`, `adriank/ObjectPath`, `fabiocaccamo/python-benedict`. The GitHub advisory database and `api.github.com` repo endpoints were not reachable, so "no advisories" means PyPI's per-project `vulnerabilities` field was empty (as in survey 01), not a proof of none.

## Per-library notes (facts not in the table)

### glom (new facts beyond survey 01)

- String paths support `*` and `**` (core.py L49 `PATH_STAR = True`; L641-662). The comment in the source says the behaviour "changed in glom version 23.1"; before that, `*` was a literal key.
- `*` is implemented by `_extend_children`: for items with a `keys` and `get` handler it calls `keys(item)` then `get(item, key)`; else it iterates (`_AbstractIterable`) [L1675-1697]. For plain objects `keys` is `obj.__dict__.keys()` [L1900-1911]. [run] `msgs.*.upper` returned both values because each `Msg` was reached via list iteration, then `upper` via `getattr`.
- `**` is a breadth-first recursive descent that deduplicates by `id()` [L1620-1630]; no depth or size cap found.
- A path segment that names a method returns the bound method without calling it ([run] `last.model_dump`). Calls only happen via `T(...)`/`Call` spec objects, not string paths.
- Missing values raise `PathAccessError` unless `default=` is passed; `*` swallows per-child `PathAccessError`.

### pydash

- `get(obj, path, default)` semantics: try `obj[key]` (and `obj[int(key)]`), then `getattr`, per segment [helpers.py L145-215]. Dicts/lists/Mapping/Sequence are never `getattr`'d (so `{"a": 1}.keys` is not reachable) [helpers.py L165-167].
- Restricted-key check covers names that begin and end with `__` only [helpers.py L222-231].
- No filter or wildcard in strings. [run] `msgs.*.role` returned the default.

### dpath

- Operates on `MutableMapping`/list data; `make_walkable` uses `node.items()` or `len`/index [segments.py L10-31]. Leaves are `bytes/str/int/float/bool/None` only [L34-41].
- Walks the full document to match a glob (`search`/`values` iterate every path, then `match`) [S-dpath `__init__.py` L209-232].
- [run] a pydantic model inside the dict was treated as having no children: `dpath.values(d, "m/a")` -> `[]`, while `l/*/x` -> `[1, 2]` and `**/x` -> `[1, 2]`.

### jsonpointer

- RFC 6901 pointer only. `get_part` accepts `Mapping`, `Sequence`, or anything with `__getitem__`; no `getattr` [L285-314].

### python-box

- `Box` is a `dict` subclass that converts nested dict/list into `Box`/`BoxList` at insertion. `box_dots=True` enables `b["a.b[0].c"]` keys [box.py L521-545, L791-830]. Attribute access (`b.a.b`) falls back to `object.__getattribute__` for non-keys [L828-845], so Box methods and dunders are reachable by attribute.
- It is a container with its own copy of the data, not a view over live objects. No wildcard or filter syntax.

### objectpath

- Query language with `$` root, `.`, `..`, `[@.x>1]` filters, arithmetic and string functions. Dormant since 2018 (PyPI) / 2022 (repo).
- Live-object behaviour: on `.name`, `fst.get(name)` is tried; on any exception, `object_getter(fst, name)` is called, default `obj.__getattribute__(name)` [interpreter.py L35-61, L338-348]. No underscore filter. The `object_getter` hook can be replaced via `Tree(obj, cfg={"object_getter": fn})`.
- The root must be exactly `dict` or a native iterable type; a pydantic model as root is silently ignored (`setData` does nothing). Nested model values are reachable.
- On Python 3.13 importing it emits many `SyntaxWarning: "is" with 'int' literal` [run]. The source also uses identity comparisons with int/str literals in logic (for example `len_node is 1`, `selector[0] is "["`), which is CPython-implementation-dependent.

### python-benedict

- Dict subclass with keypath (`a.b[0].c`), keylist and keyattr features. Keypath assignment rejects keys containing the separator [keypath_util.py L16-26]. `match("l[*].x")` selects by wildcard or regex over flattened keypaths, built from `keylist_items(d)` [core/match.py]; this flattens the whole dict each call.
- Pydantic is an optional dependency used only for I/O `schema=` validation, not for path walking [README L27, L643-665]; [run] a model inside the dict is a leaf and keypath lookups through it fail.

### operator.attrgetter

- `attrgetter("a.b.c")(obj)` resolves dotted names via `getattr`; no indexing, no wildcards, no filtering, no underscore filtering [run]. Returns bound methods without calling them. Stdlib (no dependency, no maintenance question).

### Wrapper approach: JMESPath / jsonpath-ng / python-jsonpath over a lazy view

These do not walk live objects by themselves. What each requires of the value it walks (source) and what [run] showed with a ~15-line wrapper class on the toy model:

| Library | What it needs from a node | Source | [run] result with wrapper |
|---|---|---|---|
| JMESPath 1.1.0 | field: any object with `.get(name)` (`AttributeError` returns `None`); `[n]`, slices, `[*]`, flatten and `[?...]`: `isinstance(x, list)` (so sequences must be `list` instances or subclasses); value projection `.*`: `.values()` | `visitor.py` L134-139, L173-175, L202-210, L272-290 | `last.upper`, `msgs[*].upper`, `msgs[?role=='a'].content`, `msgs[-1].role`, `msgs[*].content | [0]` all correct. `Options(dict_cls=...)` only affects multi-select hash output. |
| jsonpath-ng 1.17.0 (core and `ext`) | field: `datum.value.get(field, NOT_SET)` (any object with `.get`; `TypeError`/`AttributeError` -> no match); `Index`/`[*]` require list-like behaviour | `jsonpath.py` L759-775, L806, L911 | `last.upper`, `msgs[*].upper`, `msgs[0].role` and the `ext` filter `msgs[?role=='a'].content` all correct over the same wrapper. |
| python-jsonpath 2.4.0 | `Mapping`/`Sequence` instances; `Environment.getitem` is an overridable hook defaulting to `obj[key]` (survey 01) | `jsonpath/env.py` L555-565 | `$.last.upper`, `$.msgs[*].upper`, `$.msgs[?@.role=='a'].content` correct over a `Mapping` subclass whose `__getitem__` rejects `_`-prefixed names and a list-of-wrapped-items. |

Observations on the wrapper approach:
- The wrapper (not the library) decides which attributes are readable, which in these [run] checks meant a `startswith("_")` rule at the wrapper boundary; library code had no hook for that.
- Wrappers for lists had to be materialised per access (JMESPath and jsonpath-ng test `isinstance(..., list)`); child items were still wrapped lazily, so `model_dump()` was not called.
- A wrapped value that is a pydantic model but not wrapped (e.g. inside a list not converted) is invisible to JMESPath/jsonpath-ng/python-jsonpath (they call `.get`/`[]` on it and get nothing). My first python-jsonpath run returned `[]` for exactly this reason until list items were wrapped.

## Libraries/mechanisms checked but not found suitable

- `jsonpath-rw` 1.4.0: sdist only, last release 2015 [P]; not examined further.
- No other maintained library surfaced in these sources that combines live-object attribute walking, wildcards, filters and a string syntax. I did not search beyond the ticket's list and the two additional candidates (`jsonpath-rw`, `python-jsonpath`).

## Explicit answer to "does a suitable library exist"

By the ticket's criteria (reads properties on live objects, safe against underscore/dunder, list wildcards, simple filters, no code execution, string round-trip): **no single library in the checked set satisfies all of them.** The nearest partial matches are `glom` (live objects, wildcards, no underscore/dunder filtering, no string filters) and `pydash` (live objects, dunder-bounded names blocked, no wildcards, no filters). JMESPath, `jsonpath-ng`, and `python-jsonpath` provide wildcards and filters but only over dict/list-like nodes (a wrapper or dump).
