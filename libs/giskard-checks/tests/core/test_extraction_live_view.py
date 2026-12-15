"""Behaviour of ``resolve`` over a live read-only view of the Trace.

Everything is asserted through ``resolve(trace, key)`` only.
"""

from typing import Any

import pytest
from giskard.checks.core._plain_view import to_plain
from giskard.checks.core.extraction import (
    NoMatch,
    _is_list_expression,  # pyright: ignore[reportPrivateUsage]
    resolve,
)
from giskard.checks.core.interaction import Interaction, Trace
from pydantic import BaseModel, ConfigDict, Field


class PropertyTrace(Trace[str, Any], frozen=True):
    @property
    def first_outputs(self) -> Any:
        return self.interactions[0].outputs if self.interactions else None

    @property
    def _secret(self) -> str:
        return "hidden"


def _property_trace() -> PropertyTrace:
    return PropertyTrace(
        interactions=[
            Interaction(inputs="q0", outputs="a0"),
            Interaction(inputs="q1", outputs="a1"),
        ]
    )


def test_public_property_on_trace_subclass_is_visible():
    assert resolve(_property_trace(), "trace.first_outputs") == "a0"


def test_public_property_is_selectable_but_absent_from_dumps():
    trace = _property_trace()
    assert resolve(trace, "trace.first_outputs") == "a0"
    assert "first_outputs" not in trace.model_dump()


@pytest.mark.parametrize(
    "key",
    [
        "trace._secret",
        "trace.__class__",
        "trace.__dict__",
        "trace.model_dump",
        "trace.model_config",
        "trace.model_fields",
        "trace.last.__class__",
        "trace.last.__dict__",
        "trace.last.model_dump",
        "trace.last.model_config",
    ],
)
def test_hidden_names_resolve_to_no_match(key: str):
    trace = PropertyTrace(
        interactions=[Interaction(inputs="q", outputs="a", metadata={"_private": 1})]
    )
    assert resolve(trace, key) == NoMatch(key=key)


def test_underscore_mapping_keys_are_visible():
    trace = Trace[str, str](
        interactions=[
            Interaction(
                inputs="q",
                outputs="a",
                metadata={"_x": 1, "__class__": "c", "nested": {"_y": 2}},
            )
        ]
    )
    assert resolve(trace, "trace.last.metadata._x") == 1
    assert resolve(trace, "trace.last.metadata.nested._y") == 2
    assert resolve(trace, "trace.last.metadata.__class__") == "c"
    assert sorted(resolve(trace, "trace.last.metadata.*"), key=str) == [
        1,
        "c",
        {"_y": 2},
    ]


def test_non_pydantic_object_in_metadata_is_unreachable():
    class Holder:
        secret = "s3cret"  # noqa: S105  # pragma: allowlist secret

        def __init__(self) -> None:
            self.token = "tok"  # noqa: S105

    trace = Trace[str, str](
        interactions=[Interaction(inputs="q", outputs="a", metadata={"obj": Holder()})]
    )
    for key in (
        "trace.last.metadata.obj.secret",
        "trace.last.metadata.obj.token",
        "trace.last.metadata.obj.__dict__",
        "trace.last.metadata.obj.*",
    ):
        result = resolve(trace, key)
        assert result == NoMatch(key=key) or result == []


def test_tuple_outputs_keep_their_type():
    from collections import namedtuple

    Answer = namedtuple("Answer", ["city", "country"])  # noqa: PYI024
    trace = Trace[str, Any](
        interactions=[Interaction(inputs="q", outputs=Answer("Paris", "France"))]
    )
    assert resolve(trace, "trace.last.outputs") == Answer("Paris", "France")
    assert type(resolve(trace, "trace.last.outputs")) is Answer
    assert resolve(trace, "trace.last.outputs[0]") == "Paris"


def test_missing_value_is_no_match():
    trace = Trace[str, str]()
    assert resolve(trace, "trace.last.outputs") == NoMatch(key="trace.last.outputs")
    assert resolve(trace, "trace.nope.x") == NoMatch(key="trace.nope.x")


def test_invalid_syntax_still_raises():
    with pytest.raises(Exception):  # noqa: B017, PT011
        resolve(Trace[str, str](), "trace.last.outputs[")


def test_filters_are_rejected():
    trace = Trace[str, Any](
        interactions=[Interaction(inputs="q", outputs={"role": "a"})]
    )
    with pytest.raises(Exception):  # noqa: B017, PT011
        resolve(trace, "trace.interactions[?(@.outputs.role=='a')].inputs")


# --- parity with the frozen dump-based implementation ---------------------------


def _restore_last(node: Any) -> None:
    if isinstance(node, dict):
        if isinstance(node.get("interactions"), list):
            node["last"] = node["interactions"][-1] if node["interactions"] else None
        for child in list(node.values()):
            _restore_last(child)
    elif isinstance(node, list):
        for child in node:
            _restore_last(child)


def _strip_nested_last(node: Any) -> Any:
    """Drop ``last`` from dumped traces inside a selected subtree.

    A whole nested trace dumped through ``model_dump()`` no longer carries the
    ``last`` property (deliberate, same as the whole-trace dump), so subtree
    results are compared without it. Direct ``.last`` selections are unaffected.
    """
    if isinstance(node, dict):
        return {
            k: _strip_nested_last(v)
            for k, v in node.items()
            if not (k == "last" and "interactions" in node)
        }
    if isinstance(node, list):
        return [_strip_nested_last(v) for v in node]
    return node


def _reference_resolve(trace: Trace, key: str) -> Any:  # pyright: ignore[reportMissingTypeArgument]
    """The pre-live-view behaviour, frozen: run the path over ``model_dump()``."""
    from jsonpath_ng import parse

    expression = parse(key)
    dump = trace.model_dump()
    if key != "trace":
        # ``last`` used to be a computed field in the dump; it is now a plain
        # property, so only the whole-trace dump (deliberately) lost it. Nested
        # traces (``trace.sessions[...]``) had it too, so restore it everywhere.
        _restore_last(dump)
    matches = expression.find({"trace": dump})
    if len(matches) > 1 or _is_list_expression(expression):
        return [m.value for m in matches]
    return matches[0].value if matches else NoMatch(key=key)


class SessionTrace(Trace[Any, Any], frozen=True):
    """Realistic multi-session trace: each session is itself a trace."""

    sessions: list[Trace[Any, Any]] = Field(default_factory=list)
    by_user: dict[str, Trace[Any, Any]] = Field(default_factory=dict)


def _session_trace() -> SessionTrace:
    first = Trace[Any, Any](
        interactions=[
            Interaction(
                inputs="hi",
                outputs={"answer": "hello", "text": "hello"},
                metadata={"context": ["c1"], "session_id": "s1"},
            ),
            Interaction(inputs="bye", outputs={"answer": "ciao"}),
        ],
        annotations={"channel": "chat"},
    )
    second = Trace[Any, Any](
        interactions=[
            Interaction(inputs="q", outputs="only", metadata={"session_id": "s2"})
        ]
    )
    return SessionTrace(
        interactions=[*first.interactions, *second.interactions],
        sessions=[first, second, Trace[Any, Any]()],
        by_user={"alice": first, "bob": second},
    )


def _parity_traces() -> list[Trace[Any, Any]]:
    many = Trace[Any, Any](
        interactions=[
            Interaction(
                inputs=f"q{i}",
                outputs={"answer": f"a{i}", "text": f"t{i}", "response": f"r{i}"},
                metadata={
                    "i": i,
                    "context": [f"c{i}a", f"c{i}b"],
                    "reference_text": f"ref{i}",
                    "ctx": f"doc{i}",
                    "nested": {"deep": {"x": i}, "_hid": i},
                    "_x": i,
                },
            )
            for i in range(4)
        ],
        annotations={"run": "r1", "tags": ["a", "b"]},
    )
    one = Trace[Any, Any](
        interactions=[
            Interaction(
                inputs={"expected_keyword": "k", "expected_pattern": "p"},
                outputs="only",
                metadata={"only_key": "v"},
            )
        ]
    )
    return [many, one, Trace[Any, Any](), _session_trace()]


def _default_check_keys() -> list[str]:
    """Collect the real ``*_key`` defaults of every library check class."""
    import giskard.checks.builtin  # noqa: F401
    import giskard.checks.judges  # noqa: F401
    from giskard.checks.core.check import Check

    keys: set[str] = set()
    seen: set[type] = set()
    stack: list[type] = [Check]
    while stack:
        cls = stack.pop()
        if cls in seen:
            continue
        seen.add(cls)
        stack.extend(cls.__subclasses__())
        if not cls.__module__.startswith("giskard.checks"):
            continue
        for name, field in getattr(cls, "model_fields", {}).items():
            if (name == "key" or name.endswith("_key")) and isinstance(
                field.default, str
            ):
                keys.add(field.default)
    return sorted(keys)


_SESSION_KEYS = [
    "trace.sessions",
    "trace.sessions[0].interactions",
    "trace.sessions[0].last.outputs",
    "trace.sessions[1].last.outputs",
    "trace.sessions[2].last",
    "trace.sessions[*].last.outputs",
    "trace.sessions[*].interactions[0].inputs",
    "trace.sessions[0].annotations.channel",
    "trace.sessions[0].interactions[0].metadata.context",
    "trace.sessions[-1].interactions",
    "trace.sessions[0:2].last.inputs",
    "trace.by_user.alice.last.outputs",
    "trace.by_user.*.last.inputs",
    "trace.by_user.nobody.last",
    "trace..session_id",
    "trace.sessions..answer",
]

_SYNTAX_KEYS = [
    *_SESSION_KEYS,
    # default keys of the checks
    "trace.last.inputs",
    "trace.last.inputs.expected_keyword",
    "trace.last.inputs.expected_pattern",
    "trace.last.outputs",
    "trace.last.outputs.answer",
    "trace.last.outputs.response",
    "trace.last.metadata.context",
    "trace.last.metadata.reference_text",
    # single match
    "trace.interactions[0].inputs",
    "trace.interactions[-1].metadata.i",
    "trace.annotations.run",
    "trace.last.metadata.nested.deep",
    "trace.last.metadata._x",
    "trace.last.metadata.nested._hid",
    "trace.._x",
    "trace..metadata._x",
    "trace..nested.*",
    # whole subtrees (dumped to plain data)
    "trace.last",
    "trace.interactions",
    "trace.interactions[1]",
    "trace",
    # wildcard
    "trace.interactions[*].outputs.text",
    "trace.last.metadata.*",
    "trace.last.outputs.*",
    "trace.*",
    "trace.annotations.tags[*]",
    # slice / union
    "trace.interactions[1:3].inputs",
    "trace.interactions[:2].metadata.i",
    "trace.interactions[0,2].outputs.answer",
    "trace.last.outputs['answer','text']",
    # descendants
    "trace..ctx",
    "trace..x",
    "trace..missing",
    "trace..answer",
    # no match
    "trace.nope.x",
    "trace.last.nope",
    "trace.interactions[99].inputs",
]
# Real defaults of the checks, so a new default key is covered automatically.
_PARITY_KEYS = [
    *_SYNTAX_KEYS,
    *(k for k in _default_check_keys() if k not in _SYNTAX_KEYS),
]


@pytest.mark.parametrize("key", _PARITY_KEYS, ids=str)
@pytest.mark.parametrize("index", range(4), ids=["many", "one", "empty", "sessions"])
def test_resolve_matches_the_dump_based_reference(index: int, key: str):
    trace = _parity_traces()[index]
    assert _strip_nested_last(resolve(trace, key)) == _strip_nested_last(
        _reference_resolve(trace, key)
    )


class RaisingTrace(Trace[str, Any], frozen=True):
    @property
    def boom(self) -> Any:
        raise ValueError("boom")

    @property
    def fine(self) -> str:
        return "ok"


def _raising_trace() -> RaisingTrace:
    return RaisingTrace(interactions=[Interaction(inputs="q", outputs="a")])


def test_raising_property_raises_on_direct_access():
    with pytest.raises(ValueError, match="boom"):
        resolve(_raising_trace(), "trace.boom")


def test_raising_property_is_skipped_by_descendants_and_other_selectors():
    trace = _raising_trace()
    assert resolve(trace, "trace.fine") == "ok"
    assert resolve(trace, "trace..fine") == ["ok"]
    assert resolve(trace, "trace..outputs") == ["a", "a"]
    assert "ok" in resolve(trace, "trace..*")
    assert "ok" in resolve(trace, "trace.*")


class AttributeErrorTrace(Trace[str, Any], frozen=True):
    @property
    def missing(self) -> Any:
        raise AttributeError("missing")


def test_attribute_error_property_is_skipped_on_enumeration():
    trace = AttributeErrorTrace(interactions=[Interaction(inputs="q", outputs="a")])
    assert resolve(trace, "trace.missing") == NoMatch(key="trace.missing")
    assert "missing" not in trace_keys(trace)
    assert resolve(trace, "trace..outputs") == ["a", "a"]
    assert len(resolve(trace, "trace.*")) == 3


def trace_keys(trace: Trace[str, Any]) -> list[Any]:
    return list(to_plain(trace))


class TestExtraFieldsShadowingPydanticApi:
    """Extra fields named like pydantic API members return the extra value."""

    def test_extra_named_like_api_method_returns_the_extra_value(self):
        class Loose(BaseModel):
            model_config = ConfigDict(extra="allow")

        out = Loose.model_validate({"model_dump": "x", "copy": "y"})
        trace = Trace(interactions=[Interaction(inputs="q", outputs=out)])
        assert resolve(trace, "trace.last.outputs.model_dump") == "x"
        assert resolve(trace, "trace.last.outputs.copy") == "y"
