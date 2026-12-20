import os
import subprocess
import sys
from importlib.util import find_spec

import pytest

HEAVY = [
    "numpy",
    "griffe",
    "posthog",
    "giskard.agents.workflow",
    "giskard.agents.generators",
    "giskard.agents.tools",
    "giskard.agents.embeddings",
]


def _run(code: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "DO_NOT_TRACK": "1"}
    return subprocess.run(
        [sys.executable, "-I", "-c", code],
        env=env,
        capture_output=True,
        text=True,
    )


def test_templates_import_skips_heavy_modules():
    result = _run(
        f"import sys, giskard.agents.templates\n"
        f"print([m for m in {HEAVY!r} if m in sys.modules])"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_public_names_still_resolve():
    import giskard.agents as ga

    for name in ga.__all__:
        if name == "LLMGenerator" and find_spec("any_llm") is None:
            continue  # optional extra; its ImportError is covered in test_v2.py
        assert getattr(ga, name) is not None
    assert {"ChatWorkflow", "Generator", "MessageTemplate"} <= set(dir(ga))
    assert {"__version__", "__name__"} <= set(dir(ga))


def test_lazy_table_matches_all():
    import giskard.agents as ga

    assert set(ga._LAZY) == set(ga.__all__) - {"__version__"}


def test_submodule_attribute_access_stays_lazy():
    result = _run(
        "import sys, giskard.agents as a\n"
        "assert 'giskard.agents.generators' not in sys.modules\n"
        "a.generators.BaseGenerator; a.workflow.ChatWorkflow\n"
        "print('ok')"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_unknown_name_raises_attribute_error():
    import giskard.agents as ga

    with pytest.raises(AttributeError):
        ga.NoSuchName


@pytest.mark.skipif(find_spec("any_llm") is None, reason="any-llm extra not installed")
def test_legacy_run_does_not_load_any_llm_sdk():
    result = _run(
        "import sys\n"
        "from giskard.agents import ChatWorkflow\n"
        "from giskard.agents.generators import Generator\n"
        "wf = ChatWorkflow(generator=Generator(model='openai/gpt-4o')).chat('hi')\n"
        "wf._chat_type()\n"
        "print([m for m in ('any_llm', 'openai', 'anthropic', 'giskard.agents._v2') if m in sys.modules])"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"
