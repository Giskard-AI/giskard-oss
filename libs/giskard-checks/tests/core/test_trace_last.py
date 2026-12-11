from giskard.checks.core.extraction import resolve
from giskard.checks.core.interaction import Interaction, Trace


def _trace() -> Trace[str, str]:
    return Trace[str, str](
        interactions=[
            Interaction(inputs="a", outputs="b"),
            Interaction(inputs="c", outputs="d"),
        ]
    )


def test_last_returns_last_interaction_or_none():
    assert _trace().last == _trace().interactions[-1]
    assert Trace[str, str]().last is None


def test_dump_has_no_last_key():
    assert "last" not in _trace().model_dump()
    assert "last" not in Trace[str, str]().model_dump()


def test_dump_with_last_still_loads():
    dump = {**_trace().model_dump(), "last": {"inputs": "c", "outputs": "d"}}
    loaded = Trace[str, str].model_validate(dump)
    assert loaded == _trace()
    assert "last" not in loaded.model_dump()


def test_paths_through_last_resolve():
    trace = _trace()
    assert resolve(trace, "trace.last.outputs") == "d"
    assert resolve(trace, "trace.last.inputs") == "c"
