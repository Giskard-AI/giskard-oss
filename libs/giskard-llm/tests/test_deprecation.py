"""Importing giskard-llm warns once, naming the replacement and the removal release."""

import subprocess
import sys

CODE = "import giskard.llm, giskard.llm.chat, giskard.llm.types"


def test_import_emits_one_deprecation_warning():
    # Fresh interpreter: the import warning fires at first import only, even with
    # the "always" filter and several submodule imports.
    proc = subprocess.run(
        [sys.executable, "-W", "always::DeprecationWarning", "-c", CODE],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stderr.count("DeprecationWarning") == 1
    for needle in (
        "giskard-llm is deprecated",
        "giskard-agents[any-llm]",
        "any_llm",
        "the next major release",
        "docs/support-policy.md",
    ):
        assert needle in proc.stderr
