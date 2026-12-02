"""Importing the libraries must not trigger the giskard-llm deprecation warning."""

import subprocess
import sys


def test_importing_agents_does_not_warn():
    proc = subprocess.run(
        [
            sys.executable,
            "-W",
            "error::DeprecationWarning",
            "-c",
            "import giskard.agents",
        ],
        capture_output=True,
        text=True,
    )
    assert "giskard-llm is deprecated" not in proc.stderr, proc.stderr
