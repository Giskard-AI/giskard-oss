from giskard.checks.core.judge import LLMChatJudge


def test_model_json_schema_builds_with_a_generator_field():
    # Raised PydanticInvalidForJsonSchema when `generator` used a plain validator.
    assert "generator" in LLMChatJudge.model_json_schema()["properties"]
