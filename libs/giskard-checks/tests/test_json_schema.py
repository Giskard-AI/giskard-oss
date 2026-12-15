from giskard.checks.core.judge import LLMChatJudge


def test_model_json_schema_builds_with_a_generator_field():
    # Raised PydanticInvalidForJsonSchema when `generator` used a plain validator.
    assert "generator" in LLMChatJudge.model_json_schema()["properties"]


def test_generator_field_schema_is_a_fixed_object():
    # Must not depend on any-llm being installed.
    generator = LLMChatJudge.model_json_schema()["properties"]["generator"]
    assert [o["type"] for o in generator["anyOf"]] == ["object", "null"]
