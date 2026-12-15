from typing import Any

from giskard.checks import Interaction, Trace, resolve, selectable
from giskard.checks.core.extraction import NoMatch


class ConvTrace(Trace[str, Any], frozen=True):
    @selectable
    def conversation_id(self) -> str | None:
        return self.last.metadata.get("conversation_id") if self.last else None

    @selectable
    def previous(self) -> Trace[str, Any]:
        return Trace[str, Any](interactions=self.interactions[:-1])

    @property
    def plain(self) -> str:
        return "not selectable"


def _trace() -> ConvTrace:
    return ConvTrace(
        interactions=[
            Interaction(inputs="q0", outputs="a0"),
            Interaction(
                inputs="q1", outputs="a1", metadata={"conversation_id": "c-42"}
            ),
        ]
    )


def test_selectables_are_selectable_but_not_dumped():
    trace = _trace()
    assert list(trace.model_dump()) == ["interactions", "annotations"]
    selected = trace.model_dump(context={"select": True})
    assert selected["last"]["outputs"] == "a1"
    assert selected["conversation_id"] == "c-42"
    assert selected["previous"]["last"]["outputs"] == "a0"
    assert resolve(trace, "trace.last.outputs") == "a1"
    assert resolve(trace, "trace.conversation_id") == "c-42"
    assert resolve(trace, "trace.previous.last.outputs") == "a0"


def test_plain_property_is_not_selectable():
    assert resolve(_trace(), "trace.plain") == NoMatch(key="trace.plain")


def test_default_trace_dump_has_no_selectables():
    assert "last" not in Trace[str, Any]().model_dump()
    assert Trace[str, Any]().model_dump(context={"select": True})["last"] is None


def test_select_dump_honors_exclude_none():
    dumped = Trace[str, Any]().model_dump(context={"select": True}, exclude_none=True)
    assert "last" not in dumped


def test_overriding_selectable_with_plain_property_hides_it():
    class Hidden(ConvTrace, frozen=True):
        @property
        def conversation_id(self) -> str | None:
            return "leak"

    dumped = Hidden(interactions=[]).model_dump(context={"select": True})
    assert "conversation_id" not in dumped


def test_select_accepts_names():
    dumped = _trace().model_dump(context={"select": {"conversation_id"}})
    assert dumped["conversation_id"] == "c-42"
    assert "last" not in dumped


def test_select_honors_include_exclude():
    trace = _trace()
    assert "last" not in trace.model_dump(context={"select": True}, exclude={"last"})
    assert list(trace.model_dump(context={"select": True}, include={"last"})) == [
        "last"
    ]
