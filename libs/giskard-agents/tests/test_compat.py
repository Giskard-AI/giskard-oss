import subprocess
import sys


def test_legacy_names_are_existing_classes():
    from giskard.agents import (
        Chat,
        Generator,
        LegacyBaseGenerator,
        LegacyChat,
        LegacyGenerator,
    )
    from giskard.agents.generators import BaseGenerator

    assert LegacyChat is Chat
    assert LegacyBaseGenerator is BaseGenerator
    assert LegacyGenerator is Generator


def test_compat_aliases_work_in_isinstance():
    from giskard.agents import Generator, LegacyChat
    from giskard.agents.compat import BaseGenerator, Chat

    assert issubclass(Generator, BaseGenerator)
    assert isinstance(LegacyChat(messages=[]), Chat)


def test_compat_import_does_not_import_any_llm():
    code = "import sys, giskard.agents.compat; print('any_llm' in sys.modules)"
    out = subprocess.run(
        [sys.executable, "-W", "error", "-c", code], capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False"
