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
