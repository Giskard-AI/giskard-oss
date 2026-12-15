"""Using giskard-llm's top-level API warns once, naming the replacement and removal."""

import subprocess
import sys


def _run(code: str) -> str:
    return subprocess.run(
        [sys.executable, "-W", "always", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    ).stderr


def test_submodule_imports_are_silent():
    # giskard-agents/-checks/-scan rely on this: they import types from submodules.
    assert "Warning" not in _run(
        "import giskard.llm, giskard.llm.chat, giskard.llm.types, giskard.llm.routing"
    )


def test_top_level_api_emits_one_deprecation_warning():
    # Fresh interpreter, "always" filter: still exactly one warning across accesses.
    stderr = _run("from giskard.llm import acompletion, LLMClient; import giskard.llm")
    assert stderr.count("FutureWarning") == 1
    for needle in (
        "giskard-llm is deprecated",
        "giskard-agents[any-llm]",
        "any_llm",
        "the next major release",
    ):
        assert needle in stderr


def test_warning_visible_under_default_filters():
    stderr = subprocess.run(
        [sys.executable, "-c", "from giskard.llm import acompletion"],
        capture_output=True,
        text=True,
        check=True,
    ).stderr
    assert "giskard-llm is deprecated" in stderr


def test_submodule_attributes_still_resolve_silently():
    assert "Warning" not in _run(
        "import giskard.llm\n"
        "giskard.llm.errors.LLMError, giskard.llm.routing.acompletion, "
        "giskard.llm.retry.should_retry"
    )


def test_every_submodule_resolves_after_bare_import_and_unknown_names_raise():
    # The old eager __init__ made utils/translators/providers attributes too.
    assert "Warning" not in _run(
        "import giskard.llm\n"
        "giskard.llm.utils, giskard.llm.translators, giskard.llm.providers\n"
        "try:\n"
        "    giskard.llm.nope\n"
        "except AttributeError:\n"
        "    pass\n"
        "else:\n"
        "    raise SystemExit('expected AttributeError')"
    )
