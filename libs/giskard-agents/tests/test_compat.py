import subprocess
import sys

import pytest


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


def test_compat_chat_message_works_in_isinstance_for_both_paths():
    pytest.importorskip("any_llm")
    from giskard.agents._v2.chat import InputMessage
    from giskard.agents.compat import ChatMessage
    from giskard.llm.types import UserMessage

    assert isinstance(UserMessage(content="a"), ChatMessage)
    assert isinstance(InputMessage(role="user", content="a"), ChatMessage)


@pytest.mark.parametrize(
    "statement",
    [
        "from giskard.agents import ChatWorkflow",
        "from giskard.agents import ChatWorkflow, Generator; ChatWorkflow(generator=Generator(model='openai/gpt-4o'))",
        "import giskard.agents.workflow",
    ],
)
def test_legacy_workflow_use_does_not_import_any_llm(statement):
    pytest.importorskip("any_llm")
    heavy = ("any_llm", "openai", "anthropic")
    code = f"import sys; {statement}; print([m for m in {heavy!r} if m in sys.modules])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "[]"


def test_is_base_generator_covers_both_paths_without_importing_any_llm():
    pytest.importorskip("any_llm")
    code = (
        "import sys\n"
        "from giskard.agents import Generator\n"
        "from giskard.agents.compat import is_base_generator\n"
        "assert is_base_generator(Generator(model='openai/gpt-4o'))\n"
        "assert not is_base_generator('x')\n"
        "assert 'any_llm' not in sys.modules\n"
        "from giskard.agents import LLMGenerator\n"
        "assert is_base_generator(LLMGenerator(model='openai/gpt-4o'))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
