from typing import Any

from giskard.checks import Interaction, Trace
from rich.console import Console


def _render(obj: Any, width: int = 40) -> str:
    console = Console(record=True, width=width, force_terminal=False)
    console.print(obj)
    return console.export_text()


def test_turns_are_numbered_with_in_out_lines():
    out = _render(
        Trace(
            interactions=[
                Interaction(inputs="hi", outputs="hello"),
                Interaction(inputs="bye", outputs="ciao"),
            ]
        )
    )
    lines = out.splitlines()
    assert "Interaction 1" in lines[0]
    assert any(line.strip().startswith("in") and "hi" in line for line in lines)
    assert any(line.strip().startswith("out") and "hello" in line for line in lines)
    assert out.index("Interaction 2") > out.index("hello")
    assert "Inputs:" not in out and "'hi'" not in out


def test_strings_keep_newlines_and_literal_brackets():
    out = _render(Interaction(inputs="a\nb", outputs="see [bold]x[/bold] [/oops]"))
    lines = [line.rstrip() for line in out.splitlines()]
    assert lines[:2] == ["in  a", "    b"]
    assert "[bold]x[/bold] [/oops]" in out


def test_non_strings_are_pretty_printed():
    out = _render(Interaction(inputs={"k": [1, 2]}, outputs=None))
    assert "{'k': [1, 2]}" in out
    assert "None" in out


def test_long_values_are_wrapped_not_truncated():
    text = "word " * 60
    out = _render(Interaction(inputs="q", outputs=text.strip()), width=40)
    assert "…" not in out and "..." not in out
    assert out.count("word") == 60


def test_no_marker_or_metadata():
    out = _render(
        Trace(
            interactions=[
                Interaction(inputs="q", outputs="a", metadata={"m": "SECRET"})
            ]
        )
    )
    assert "SECRET" not in out and "✗" not in out


def test_custom_trace_override_is_untouched():
    class T(Trace[str, str], frozen=True):
        def __rich_console__(self, console, options):
            yield "custom!"

    assert _render(T()).strip() == "custom!"
