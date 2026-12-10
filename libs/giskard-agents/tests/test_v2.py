import subprocess
import sys

import pytest

pytestmark = pytest.mark.any_llm


def _completion(text: str):
    from any_llm.types.completion import ChatCompletion, ChatCompletionMessage, Choice

    return ChatCompletion(
        id="x",
        created=0,
        model="fake",
        object="chat.completion",
        choices=[
            Choice(
                index=0,
                finish_reason="stop",
                message=ChatCompletionMessage(role="assistant", content=text),
            )
        ],
    )


@pytest.fixture
def fake_backend(monkeypatch):
    from any_llm import AnyLLM

    calls = []

    class Fake:
        async def acompletion(self, **kwargs):
            calls.append(kwargs)
            return _completion("pong")

    def create(provider, **kwargs):
        calls.append({"provider": provider, **kwargs})
        return Fake()

    monkeypatch.setattr(AnyLLM, "create", staticmethod(create))
    return calls


async def test_complete(fake_backend):
    from giskard.agents import LLMGenerator

    response = await LLMGenerator(model="fake/m").complete(
        [{"role": "user", "content": "ping"}]
    )
    assert response.choices[0].message.content == "pong"
    assert fake_backend[0]["provider"] == "fake"
    assert fake_backend[0]["max_retries"] == 0
    assert fake_backend[1]["model"] == "m"


async def test_chat_returns_new_chat(fake_backend):
    from giskard.agents import LLMGenerator
    from giskard.agents._v2 import Chat

    chat = await LLMGenerator(model="fake/m").chat("ping").run()
    assert isinstance(chat, Chat)
    assert chat.transcript == "[user]: ping\n[assistant]: pong"
    assert getattr(chat.last, "content") == "pong"


async def test_bad_model_string():
    from giskard.agents import LLMGenerator

    with pytest.raises(ValueError, match="provider"):
        await LLMGenerator(model="nope").complete([])


def test_compat_unions_include_both_paths():
    from giskard.agents import LegacyBaseGenerator, LegacyChat, LLMGenerator
    from giskard.agents._v2 import Chat as NewChat
    from giskard.agents.compat import BaseGenerator, Chat

    assert isinstance(LegacyChat(messages=[]), Chat)
    assert isinstance(NewChat(messages=[]), Chat)
    assert issubclass(LegacyBaseGenerator, BaseGenerator)
    assert isinstance(LLMGenerator(model="a/b"), BaseGenerator)


def test_new_chat_output():
    from giskard.agents._v2 import Chat
    from pydantic import BaseModel

    class Out(BaseModel):
        a: int

    chat = Chat(
        messages=[{"role": "assistant", "content": '{"a": 1}'}], output_model=Out
    )
    assert chat.output == Out(a=1)  # dict assistant turn is promoted to the model


def test_without_extra_names_the_extra_and_base_imports_survive():
    code = (
        "import sys; sys.modules['any_llm'] = None\n"
        "import giskard.agents, giskard.agents.compat as c\n"
        "assert c.Chat is giskard.agents.LegacyChat\n"
        "try:\n    giskard.agents.LLMGenerator\n"
        "except ImportError as e:\n    print(e)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "giskard-agents[any-llm]" in out.stdout
