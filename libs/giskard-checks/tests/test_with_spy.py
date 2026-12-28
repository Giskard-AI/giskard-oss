import time
from typing import Any

from giskard.checks import Interact, Scenario, Trace, WithSpy


def _count_turns(inputs: str, trace: Trace[Any, Any]) -> str:
    time.sleep(0)
    return f"turn {len(trace.interactions) + 1}"


async def test_with_spy_keeps_the_interaction_session():
    scenario = Scenario("named session")
    for text in ("one", "two"):
        scenario.add_interaction(
            WithSpy(
                interaction_generator=Interact(
                    inputs=text, outputs=_count_turns, session="bob"
                ),
                target="time.sleep",
            )
        )

    interactions = (await scenario.run()).final_trace.interactions

    assert [i.session for i in interactions] == ["bob", "bob"]
    # The target only sees the turns of its own session.
    assert [i.outputs for i in interactions] == ["turn 1", "turn 2"]
    assert [i.metadata["time.sleep"]["call_count"] for i in interactions] == [1, 1]


def test_scenario_keeps_the_spied_interaction_when_it_sets_no_session():
    interact = Interact(inputs="hi", outputs=_count_turns, session="bob")
    spied = WithSpy(interaction_generator=interact, target="time.sleep")

    unset = Scenario("no session").add_interaction(spied)
    own_session = Scenario("own session").session("alice").add_interaction(spied)

    assert unset.steps[0].interacts[0] is spied
    assert own_session.steps[0].interacts[0] is spied


async def test_scenario_session_applies_to_a_spied_interaction():
    def spied(session: str | None = None) -> WithSpy[Any, Any, Any]:
        return WithSpy(
            interaction_generator=Interact(
                inputs="hi", outputs=_count_turns, session=session
            ),
            target="time.sleep",
        )

    scenario = (
        Scenario("builder sessions")
        .interact("secret", _count_turns, session="alice")
        .session("bob")
        .add_interaction(spied())
        .add_interactions(spied(), spied(session="carol"))
    )

    interactions = (await scenario.run()).final_trace.interactions

    assert [(i.session, i.outputs) for i in interactions] == [
        ("alice", "turn 1"),
        ("bob", "turn 1"),
        ("bob", "turn 2"),
        ("carol", "turn 1"),
    ]
