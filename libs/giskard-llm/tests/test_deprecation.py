"""Using giskard-llm's top-level API warns once, naming the replacement and removal."""

import subprocess
import sys


def _run(code: str) -> str:
    return subprocess.run(
        [sys.executable, "-W", "always::DeprecationWarning", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    ).stderr


def test_submodule_imports_are_silent():
    # giskard-agents/-checks/-scan rely on this: they import types from submodules.
    assert "DeprecationWarning" not in _run(
        "import giskard.llm, giskard.llm.chat, giskard.llm.types, giskard.llm.routing"
    )


def test_top_level_api_emits_one_deprecation_warning():
    # Fresh interpreter, "always" filter: still exactly one warning across accesses.
    stderr = _run("from giskard.llm import acompletion, LLMClient; import giskard.llm")
    assert stderr.count("DeprecationWarning") == 1
    for needle in (
        "giskard-llm is deprecated",
        "giskard-agents[any-llm]",
        "any_llm",
        "the next major release",
        "docs/support-policy.md",
    ):
        assert needle in stderr
