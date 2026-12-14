import subprocess
import sys

import pytest

# Provider SDKs must load on first use, not on `import giskard.checks`: any-llm alone
# adds ~1s (it imports openai and anthropic eagerly).
HEAVY = ("any_llm", "openai", "anthropic")


def test_import_does_not_load_provider_sdks():
    pytest.importorskip("any_llm")  # only meaningful when the extra is installed
    code = (
        f"import sys, giskard.checks; print([m for m in {HEAVY!r} if m in sys.modules])"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "[]"
