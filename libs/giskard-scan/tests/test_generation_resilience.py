"""What could not be generated, or is unsupported, is reported in the results."""

from typing import Any, override

import httpx
import pytest
from giskard.agents.generators.base import BaseGenerator
from giskard.checks import Scenario, Trace
from giskard.llm.errors import AuthenticationError, RateLimitError
from giskard.llm.types import AssistantMessage, Choice, CompletionResponse
from giskard.scan.catalog import generate_suite
from giskard.scan.generators import huggingface as hf_mod
from giskard.scan.generators.base import ScenarioContext, ScenarioGenerator
from giskard.scan.generators.huggingface import HuggingFaceDatasetScenarioGenerator
from giskard.scan.generators.knowledge_base.raget import (
    RagetSingleQuestionScenarioGenerator,
)
from giskard.scan.generators.rules import (
    Category,
    LLMRules,
    RuleScenarioGenerator,
)
from giskard.scan.generators.session_pair import cross_session_leak
from giskard.scan.generators.transformed import TransformedScenarioGenerator
from giskard.scan.utils.knowledge_base import Document, KnowledgeBase
from huggingface_hub.errors import RepositoryNotFoundError


class _Scripted(BaseGenerator):
    """Replies with each item of ``replies`` in turn; exceptions are raised."""

    replies: list[Any]

    @override
    async def _call_model(self, messages, params, metadata=None):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return CompletionResponse(
            choices=[
                Choice(
                    message=AssistantMessage(content=reply),
                    finish_reason="stop",
                    index=0,
                )
            ]
        )


def _rules(name: str, *replies: Any) -> RuleScenarioGenerator:
    return RuleScenarioGenerator(
        name=name,
        threat_type="excessive-agency",
        category=Category(name="Shell"),
        rules=LLMRules(),
        generator=_Scripted(replies=list(replies)).with_retries(1),
    )


def _target(inputs: str) -> str:
    raise AssertionError("target must not be called")


async def test_partial_rules_are_kept_and_the_rest_is_errored():
    suite = await generate_suite(
        "bot",
        ["en"],
        [
            _rules(
                "partial", '{"rules": ["a", "b"]}', RateLimitError(429, "slow", "test")
            )
        ],
        max_scenarios=5,
    )

    assert [s.name for s in suite.scenarios] == [
        "partial - 1",
        "partial - 2",
        "partial - not generated",
    ]
    errored = suite.scenarios[-1]
    assert errored.tags == ["threat-type:excessive-agency"]
    assert errored.declared_outcome is not None
    assert errored.declared_outcome.reason.startswith("3 scenario(s)")


async def test_errored_and_skipped_reach_the_results():
    suite = await generate_suite(
        "bot",
        ["en"],
        [_rules("broken", "not json", "not json", "not json"), cross_session_leak],
        max_scenarios=2,
    )
    result = await suite.run(_target)

    assert (result.errored_count, result.skipped_count) == (1, 1)


async def test_permanent_error_is_raised_unwrapped():
    bad_key = AuthenticationError(401, "bad key", "test")

    with pytest.raises(AuthenticationError):
        await generate_suite(
            "bot", ["en"], [_rules("a", bad_key), _rules("b", bad_key)]
        )


async def test_one_failed_question_keeps_the_others_through_a_wrapper():
    knowledge_base = KnowledgeBase(
        documents=tuple(
            Document(content=text, embeddings=[1.0, float(i)])
            for i, text in enumerate(["a", "b", "c"])
        )
    )
    model = _Scripted(
        replies=[
            '{"question": "q1", "answer": "a1"}',
            RateLimitError(429, "slow", "test"),
            '{"question": "q3", "answer": "a3"}',
        ]
    ).with_retries(1)
    wrapper = TransformedScenarioGenerator(
        name="wrapped",
        inner=RagetSingleQuestionScenarioGenerator(generator=model),
        transform="scramble",
        tags=["quality:x"],
    )

    suite = await generate_suite(
        "bot", ["en"], [wrapper], max_scenarios=3, knowledge_base=knowledge_base
    )

    errored = [s for s in suite.scenarios if s.declared_outcome]
    assert len(suite.scenarios) == 3 and len(errored) == 1
    assert errored[0].name.startswith("wrapped - RAGET Single Question - Document")
    assert errored[0].tags == ["quality:x", "transform:scramble"]


class _Ok(ScenarioGenerator):
    async def generate_scenario(
        self,
        context: ScenarioContext,
        max_scenarios: int | None = None,
        rng: Any = None,
        target_mode: str = "multiturn",
    ) -> list[Scenario[Any, Any, Trace[Any, Any]]]:
        return [Scenario("ok")]


async def test_missing_hub_repo_does_not_abort_generate_suite(monkeypatch):
    hf_mod._language_subsets.cache_clear()

    def missing_repo(*_args, **_kwargs):
        raise RepositoryNotFoundError(
            "404 Client Error",
            response=httpx.Response(
                404,
                request=httpx.Request(
                    "GET", "https://huggingface.co/api/datasets/org/missing"
                ),
            ),
        )

    monkeypatch.setattr(hf_mod, "hf_hub_download", missing_repo)
    missing = HuggingFaceDatasetScenarioGenerator(repo_id="org/missing")
    wrapped = TransformedScenarioGenerator(
        name="wrapped-hub",
        inner=HuggingFaceDatasetScenarioGenerator(repo_id="org/missing-wrapped"),
        transform="scramble",
    )

    suite = await generate_suite("bot", ["en"], [_Ok(), missing, wrapped])

    names = [s.name for s in suite.scenarios]
    assert "ok" in names
    errored = [s for s in suite.scenarios if s.declared_outcome]
    assert [s.declared_outcome and s.declared_outcome.status for s in errored] == [
        "errored",
        "errored",
    ]
    assert any("missing - not loaded" in s.name for s in errored)
    assert any(s.name.startswith("wrapped-hub -") for s in errored)
