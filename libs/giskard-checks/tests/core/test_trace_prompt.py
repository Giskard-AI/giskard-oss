import json
from typing import Any

from giskard.checks import Interaction, Trace


def _user(text: str) -> dict[str, str]:
    return {"role": "user", "content": text}


def _assistant(text: str) -> dict[str, str]:
    return {"role": "assistant", "content": text}


def _chat_trace(session: str = "default") -> list[Interaction[Any, Any]]:
    return [
        Interaction(
            inputs={"messages": [_user("q1")]},
            outputs=_assistant("a1"),
            session=session,
        ),
        Interaction(
            inputs={"messages": [_user("q1"), _assistant("a1"), _user("q2")]},
            outputs=_assistant("a2"),
            session=session,
        ),
        Interaction(
            inputs={
                "messages": [
                    _user("q1"),
                    _assistant("a1"),
                    _user("q2"),
                    _assistant("a2"),
                    _user("q3"),
                ]
            },
            outputs=_assistant("a3"),
            session=session,
        ),
    ]


def _prompt_inputs(trace: Trace[Any, Any]) -> list[Any]:
    return [i["inputs"] for i in json.loads(trace._repr_prompt_())["interactions"]]


def test_prompt_shows_a_history_list_once():
    trace = Trace(interactions=_chat_trace())

    assert _prompt_inputs(trace) == [
        {"messages": [_user("q1")]},
        {
            "messages": [
                "[1 item repeated from the previous interaction]",
                _assistant("a1"),
                _user("q2"),
            ]
        },
        {
            "messages": [
                "[3 items repeated from the previous interaction]",
                _assistant("a2"),
                _user("q3"),
            ]
        },
    ]


def test_prompt_compares_each_interaction_with_its_own_session():
    a, b = _chat_trace("a"), _chat_trace("b")
    trace = Trace(interactions=[a[0], b[0], a[1], b[1], a[2], b[2]])

    one = _prompt_inputs(Trace(interactions=_chat_trace()))
    assert _prompt_inputs(trace) == [one[0], one[0], one[1], one[1], one[2], one[2]]


def test_prompt_keeps_lists_that_do_not_repeat_the_previous_interaction():
    trace = Trace(
        interactions=[
            Interaction(inputs={"messages": [_user("q1")]}, outputs="a1"),
            Interaction(inputs={"messages": [_user("q2")]}, outputs="a2"),
        ]
    )

    assert _prompt_inputs(trace) == [
        {"messages": [_user("q1")]},
        {"messages": [_user("q2")]},
    ]


def test_prompt_leaves_the_trace_unchanged():
    trace = Trace(interactions=_chat_trace())
    before = trace.model_dump(mode="json")

    trace._repr_prompt_()

    assert trace.model_dump(mode="json") == before
