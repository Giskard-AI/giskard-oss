"""Behaviour of ``resolve`` over a live read-only view of the Trace.

Everything is asserted through ``resolve(trace, key)`` only.
"""

from typing import Any

import pytest
from giskard.checks.core.extraction import (
    NoMatch,
    _is_list_expression,  # pyright: ignore[reportPrivateUsage]
    resolve,
)
from giskard.checks.core.interaction import Interaction, Trace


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


def _reference_resolve(trace: Trace, key: str) -> Any:  # pyright: ignore[reportMissingTypeArgument]
    """The pre-live-view behaviour, frozen: run the path over ``model_dump()``."""
    from jsonpath_ng import parse

    expression = parse(key)
    dump = trace.model_dump()
    if key != "trace":
        # ``last`` used to be a computed field in the dump; it is now a plain
        # property, so only the whole-trace dump (deliberately) lost it.
        dump["last"] = dump["interactions"][-1] if dump["interactions"] else None
    matches = expression.find({"trace": dump})
    if len(matches) > 1 or _is_list_expression(expression):
        return [m.value for m in matches]
    return matches[0].value if matches else NoMatch(key=key)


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
    return [many, one, Trace[Any, Any]()]


_PARITY_KEYS = [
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


@pytest.mark.parametrize("key", _PARITY_KEYS)
@pytest.mark.parametrize("index", range(3))
def test_resolve_matches_the_dump_based_reference(index: int, key: str):
    trace = _parity_traces()[index]
    assert resolve(trace, key) == _reference_resolve(trace, key)
