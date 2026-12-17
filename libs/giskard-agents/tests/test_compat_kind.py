import pytest

pytestmark = pytest.mark.any_llm


@pytest.mark.parametrize(
    "payload",
    [
        {"model": "openai/m"},
        {"kind": "bogus", "model": "openai/m"},
        {"kind": "any-llm", "model": "openai/m"},
    ],
)
def test_compat_union_requires_any_llm_kind(payload):
    from giskard.agents.compat import BaseGenerator
    from pydantic import TypeAdapter, ValidationError

    with pytest.raises(ValidationError):
        TypeAdapter(BaseGenerator).validate_python(payload)
    ok = TypeAdapter(BaseGenerator).validate_python({**payload, "kind": "any_llm"})
    assert type(ok).__name__ == "LLMGenerator"
