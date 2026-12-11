"""Default expressions read exactly what the former JSONPath defaults did.

The old defaults are kept here as literals (the independent source of truth);
the new ones are the per-check ``default_*_expr`` ClassVars.
"""

from collections.abc import Mapping
from typing import Any

import pytest
from giskard.checks import (
    AnswerRelevance,
    Contradiction,
    Equals,
    Groundedness,
    Interaction,
    JsonValid,
    RegexMatching,
    SemanticSimilarity,
    StringMatching,
    Toxicity,
    Trace,
)
from giskard.checks.core.extraction import NoMatch, resolve, resolve_expr
from pydantic import BaseModel


def _to_json_like(value: Any) -> Any:
    """Plain-data view of a live value (ticket 09 adds the shared helper)."""
    if isinstance(value, BaseModel):
        return value.model_dump()
    if isinstance(value, Mapping):
        return {k: _to_json_like(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [_to_json_like(v) for v in value]
    return value


class _Answer(BaseModel):
    text: str


SUBJECT = [Equals, StringMatching, RegexMatching, JsonValid, Toxicity]

DEFAULTS: list[tuple[type, str, str]] = [
    *[(cls, "default_target_expr", "trace.last.outputs") for cls in SUBJECT],
    (SemanticSimilarity, "default_target_expr", "trace.last.outputs"),
    (Groundedness, "default_target_expr", "trace.last.outputs"),
    (Contradiction, "default_target_expr", "trace.last.outputs"),
    (AnswerRelevance, "default_target_expr", "trace.last.outputs"),
    (Groundedness, "default_context_expr", "trace.last.metadata.context"),
    (Contradiction, "default_context_expr", "trace.last.metadata.context"),
    (AnswerRelevance, "default_question_expr", "trace.last.inputs"),
    (
        SemanticSimilarity,
        "default_reference_text_expr",
        "trace.last.metadata.reference_text",
    ),
]

_META = {"context": ["c1", "c2"], "reference_text": "ref"}

TRACES: dict[str, Trace] = {  # pyright: ignore[reportMissingTypeArgument]
    "string": Trace(
        interactions=[Interaction(inputs="q", outputs="a", metadata=_META)]
    ),
    "dict": Trace(
        interactions=[
            Interaction(inputs={"q": 1}, outputs={"a": [1, 2]}, metadata=_META)
        ]
    ),
    "model": Trace(
        interactions=[
            Interaction(inputs="q", outputs=_Answer(text="a"), metadata=_META)
        ]
    ),
    "no_metadata": Trace(interactions=[Interaction(inputs="q", outputs="a")]),
    "empty": Trace(interactions=[]),
}
_SESSIONS = Trace(
    interactions=[
        Interaction(inputs="a", outputs="A", session="v", metadata={"context": "cv"}),
        Interaction(inputs="b", outputs="B", session="x", metadata={"context": "cx"}),
        Interaction(inputs="c", outputs="C", session="v", metadata={"context": "cc"}),
    ]
)
TRACES["sessions_full"] = _SESSIONS
TRACES["session_view"] = _SESSIONS.session("v")


@pytest.mark.parametrize("trace_name", TRACES)
@pytest.mark.parametrize(
    ("cls", "attr", "old_key"),
    DEFAULTS,
    ids=[f"{c.__name__}.{a}" for c, a, _ in DEFAULTS],
)
def test_default_expr_matches_old_jsonpath_default(
    cls: type, attr: str, old_key: str, trace_name: str
) -> None:
    trace = TRACES[trace_name]

    new = resolve_expr(trace, getattr(cls, attr))

    # NoMatch is a model but a sentinel, not data: both engines must report it alike.
    if not isinstance(new, NoMatch):
        new = _to_json_like(new)
    assert new == resolve(trace, old_key)
