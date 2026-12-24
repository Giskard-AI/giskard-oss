# pyright: basic
import json

import pytest
from giskard.checks import Interaction, Scenario, Trace
from giskard.checks.core.extraction import resolve
from giskard.checks.core.interaction import Interact
from pydantic import computed_field


def _target(inputs: str, trace: Trace) -> Interaction:
    prev = trace.last
    seen = [i.inputs for i in trace.interactions]
    return Interaction(
        inputs=inputs,
        outputs=f"seen={seen}",
        metadata={"prev": prev.metadata.get("n") if prev else None, "n": len(seen)},
    )


async def _run(scenario: Scenario):
    return (await scenario.run(target=_target)).final_trace


@pytest.mark.asyncio
async def test_target_sees_only_its_session_and_resumes():
    s = (
        Scenario("s")
        .session("a")
        .interact("a1")
        .session("b")
        .interact("b1")
        .session("a")
        .interact("a2")
    )
    trace = await _run(s)
    assert [i.session for i in trace.interactions] == ["a", "b", "a"]
    assert trace.interactions[1].outputs == "seen=[]"  # new session: nothing carries
    assert trace.interactions[1].metadata["prev"] is None
    assert trace.interactions[2].outputs == "seen=['a1']"
    assert list(trace.sessions) == ["a", "b"]


@pytest.mark.asyncio
async def test_default_only_scenario_gets_the_trace_itself():
    trace = await _run(Scenario("s").interact("x").interact("y"))
    assert {i.session for i in trace.interactions} == {"default"}
    assert trace._scoped_to("default") is trace


@pytest.mark.asyncio
async def test_session_overrides_session_returned_by_target():
    def t(inputs: str) -> Interaction:
        return Interaction(inputs=inputs, outputs="o", session="evil")

    r = await Scenario("s").interact("x", session="mine").run(target=t)
    assert r.final_trace.interactions[0].session == "mine"


def test_empty_session_rejected():
    with pytest.raises(ValueError):
        Scenario("s").session("")
    with pytest.raises(ValueError):
        Interact(inputs="x", session="")


def _trace() -> Trace:
    return Trace(
        interactions=[
            Interaction(inputs="a", outputs="A", session="v"),
            Interaction(inputs="b", outputs="B", session="x"),
            Interaction(inputs="c", outputs="C", session="v"),
        ]
    )


def test_view_selection_jsonpath_and_full():
    t = _trace()
    v = t.sessions["v"]
    assert [i.inputs for i in v.interactions] == ["a", "c"]
    assert t.session("v").interactions[-1].outputs == "C"
    assert v.full is t
    assert resolve(t, "trace.sessions.v.last.outputs") == "C"
    assert resolve(t, "trace.sessions.v.interactions[-1].outputs") == "C"
    assert resolve(v, "trace.sessions.x.last.outputs") == "B"
    assert resolve(v, "trace.last.outputs") == "C"
    # `..` must not also walk session copies (a key that only contains "sessions").
    t2 = t.model_copy(update={"annotations": {"user_sessions": 1}})
    assert resolve(t2, "trace..user_sessions") == [1]
    assert "sessions" not in t.model_dump()
    assert len(v.model_dump()["interactions"]) == 2


@pytest.mark.asyncio
async def test_with_interaction_on_view_does_not_fork():
    t = _trace()
    out = await t.session("v").with_interaction(
        Interaction(inputs="d", outputs="D", session="v")
    )
    assert len(out.interactions) == 4 and out._full is None


class _Custom(Trace, frozen=True):
    @computed_field
    @property
    def n(self) -> int:
        return len(self.interactions)


def test_custom_trace_view_keeps_type_and_scoped_computed_fields():
    t = _Custom(interactions=_trace().interactions)
    v = t.session("x")
    assert type(v) is _Custom and v.n == 1 and t.n == 3
    assert v.model_dump()["n"] == 1


def test_single_session_prompt_identical_to_json_dump():
    t = _Custom(interactions=[Interaction(inputs="a", outputs="A")])
    assert t._repr_prompt_() == json.dumps(t.model_dump(mode="json"), indent=4)
    assert t.session("default")._repr_prompt_() == t._repr_prompt_()


def test_multi_session_prompt_is_full_dump_with_annotations():
    t = _trace().model_copy(update={"annotations": {"goal": "reach-the-vault"}})
    p = t.session("x")._repr_prompt_()
    assert p == json.dumps(t.model_dump(mode="json"), indent=4)
    assert "reach-the-vault" in p
    assert '"session": "v"' in p and '"session": "x"' in p


def test_user_repr_prompt_not_overridden():
    class T(Trace, frozen=True):
        def _repr_prompt_(self) -> str:
            return "mine"

    assert T(interactions=_trace().interactions)._repr_prompt_() == "mine"


def test_rich_groups_sessions_with_global_numbers():
    from rich.console import Console

    c = Console(record=True, width=60)
    c.print(_trace())
    out = c.export_text()
    assert out.index("session v") < out.index("Interaction 1") < out.index("session x")
    assert "Interaction 3" in out


def test_som_messages_use_full_trace_even_for_an_empty_session_view():
    from giskard.checks.core.judge import _som_messages_from_trace

    view = _trace().session("nobody")
    assert view.interactions == []
    assert len(_som_messages_from_trace(view)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("earlier", [[], ["a"]])
async def test_new_session_is_active_on_its_first_turn(earlier: list[str]):
    seen: list[tuple[str, str, int]] = []

    def record(who: str, trace: Trace) -> None:
        seen.append((who, trace.active_session, len(trace.interactions)))

    async def generator(trace: Trace):
        record("generator", trace)
        yield "g"

    def callable_input(trace: Trace) -> str:
        record("callable", trace)
        return "c"

    def target(inputs: str, trace: Trace) -> str:
        record("target", trace)
        return inputs

    for spec in (generator, callable_input):
        seen.clear()
        scenario = Scenario("s")
        for name in earlier:
            scenario.session(name).interact("x", outputs="y")
        await scenario.session("b").interact(spec).run(target=target)

        who = "generator" if spec is generator else "callable"
        assert seen == [(who, "b", 0), ("target", "b", 0)]


def test_view_reports_its_own_session():
    t = _trace()
    assert t.active_session == "v"
    assert t.session("x").active_session == "x"
