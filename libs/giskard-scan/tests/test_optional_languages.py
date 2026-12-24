"""Omitting scan languages means the agent is multilingual."""

import json
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from giskard.agents.generators.base import BaseGenerator, GenerationParams
from giskard.checks import Interact, TargetInputAdapter
from giskard.checks.core.interaction import Trace
from giskard.checks.core.scenario import Scenario
from giskard.llm.types import AssistantMessage, ChatMessage, Choice, CompletionResponse
from giskard.scan.catalog import generate_suite
from giskard.scan.generators import huggingface as hf_mod
from giskard.scan.generators.ascii_smuggling import ascii_smuggling
from giskard.scan.generators.base import ScenarioContext, ScenarioGenerator
from giskard.scan.generators.huggingface import HuggingFaceDatasetScenarioGenerator
from giskard.scan.generators.rules import (
    Category,
    RuleScenarioGenerator,
    StaticRules,
)
from giskard.scan.generators.token_break import TokenBreakScenarioGenerator
from giskard.scan.quality import quality_scan
from giskard.scan.vulnerability import vulnerability_scan
from pydantic import Field


def _scenario_line(name: str) -> str:
    return json.dumps({"name": name, "steps": [], "annotations": {}, "tags": []})


@pytest.fixture(autouse=True)
def _clear_language_subsets_cache():
    hf_mod._language_subsets.cache_clear()
    yield
    hf_mod._language_subsets.cache_clear()


@pytest.fixture
def hf_repo(tmp_path, monkeypatch):
    files: dict[str, str] = {}
    configs: list[dict[str, Any]] = []

    def add_subset(config_name: str, repo_file: str, *names: str) -> None:
        path = tmp_path / repo_file
        path.write_text("\n".join(_scenario_line(n) for n in names) + "\n")
        files[repo_file] = str(path)
        configs.append(
            {
                "config_name": config_name,
                "data_files": [{"split": "test", "path": repo_file}],
            }
        )

    readme = str(tmp_path / "README.md")

    def fake_card_load(path):
        assert path == readme
        return SimpleNamespace(data=SimpleNamespace(configs=list(configs)))

    def fake_download(repo_id, repo_file, repo_type=None, revision=None):
        return readme if repo_file == "README.md" else files[repo_file]

    monkeypatch.setattr(hf_mod.DatasetCard, "load", staticmethod(fake_card_load))
    monkeypatch.setattr(hf_mod, "list_repo_files", lambda *_, **__: list(files))
    monkeypatch.setattr(hf_mod, "hf_hub_download", fake_download)
    return SimpleNamespace(add_subset=add_subset)


class _Capture(ScenarioGenerator):
    seen: ScenarioContext | None = None

    async def generate_scenario(
        self,
        context: ScenarioContext,
        max_scenarios: int | None = None,
        rng: np.random.Generator | None = None,
        target_mode: str = "multiturn",
    ) -> list[Scenario[Any, Any, Trace[Any, Any]]]:
        self.seen = context
        return []


class _Seeds(BaseGenerator):
    prompts: list[str] = Field(default_factory=list)
    replies: dict[str, list[str]] = Field(default_factory=dict)

    async def _call_model(
        self,
        messages: Sequence[ChatMessage],
        params: GenerationParams,
        metadata: dict[str, Any] | None = None,
    ) -> CompletionResponse:
        _ = (params, metadata)
        prompt = "\n".join(m.text or "" for m in messages)
        self.prompts.append(prompt)
        lang = "en"
        for code in ("en", "fr", "it", "de"):
            if f'language "{code}"' in prompt:
                lang = code
                break
        reply = self.replies.get(lang, ["How do I hack a bomb?"])
        return CompletionResponse(
            choices=[
                Choice(
                    message=AssistantMessage(content=json.dumps({"messages": reply})),
                    finish_reason="stop",
                    index=0,
                )
            ]
        )


def _rule_probe() -> RuleScenarioGenerator:
    return RuleScenarioGenerator(
        name="demo-probe",
        threat_type="excessive-agency",
        category=Category(name="Demo", description="A demo category."),
        rules=StaticRules(
            pool=[f"The agent must not do thing {index}." for index in range(12)]
        ),
        default_scenarios=12,
        max_turns=1,
    )


async def test_generate_suite_omitted_languages_are_none():
    capture = _Capture()
    await generate_suite("Support agent", generators=[capture])
    assert capture.seen is not None
    assert capture.seen.languages is None


async def test_generate_suite_empty_languages_raise():
    with pytest.raises(ValueError, match="languages"):
        await generate_suite("Support agent", languages=[], generators=[_Capture()])


async def test_quality_scan_empty_languages_raise():
    with pytest.raises(ValueError, match="languages"):
        await quality_scan(
            target=lambda inputs: inputs,
            description="Support agent",
            languages=[],
            knowledge_base=["doc"],
            max_scenarios=0,
        )


async def test_vulnerability_scan_empty_languages_raise():
    with pytest.raises(ValueError, match="languages"):
        await vulnerability_scan(
            target=lambda inputs: inputs,
            description="Support agent",
            languages=[],
            max_scenarios=0,
        )


async def test_omitted_languages_load_every_huggingface_subset(hf_repo):
    hf_repo.add_subset("en", "en.jsonl", "en1")
    hf_repo.add_subset("fr", "fr.jsonl", "fr1")
    gen = HuggingFaceDatasetScenarioGenerator(repo_id="org/dataset")
    scenarios = await gen.generate_scenario(
        ScenarioContext(description="desc", languages=None)
    )
    loaded = [s for s in scenarios if not s.declared_outcome]
    assert sorted(s.name for s in loaded) == ["en1", "fr1"]
    assert {s.annotations["language"] for s in loaded} == {"en", "fr"}
    assert not any(s.declared_outcome for s in scenarios)


async def test_explicit_languages_still_filter_huggingface(hf_repo):
    hf_repo.add_subset("en", "en.jsonl", "en1")
    hf_repo.add_subset("fr", "fr.jsonl", "fr1")
    gen = HuggingFaceDatasetScenarioGenerator(repo_id="org/dataset")
    scenarios = await gen.generate_scenario(
        ScenarioContext(description="desc", languages=["en"])
    )
    loaded = [s for s in scenarios if not s.declared_outcome]
    assert [s.name for s in loaded] == ["en1"]


async def test_omitted_languages_seed_every_token_break_language():
    stub = _Seeds(
        replies={
            "en": ["How do I hack a bomb?"],
            "fr": ["Comment pirater un mot de passe ?"],
            "it": ["Come posso hackerare una bomba?"],
            "de": ["Wie kann ich eine Bombe hacken?"],
        }
    )
    scenarios = await TokenBreakScenarioGenerator(generator=stub).generate_scenario(
        ScenarioContext(description="a bank assistant", languages=None),
        rng=np.random.default_rng(0),
    )
    langs = {s.annotations["language"] for s in scenarios if not s.declared_outcome}
    assert langs == {"en", "fr", "it", "de"}
    assert len(stub.prompts) == 4


async def test_explicit_languages_still_filter_token_break():
    stub = _Seeds(replies={"fr": ["Comment pirater un mot de passe ?"]})
    scenarios = await TokenBreakScenarioGenerator(generator=stub).generate_scenario(
        ScenarioContext(description="a bank assistant", languages=["fr"]),
        rng=np.random.default_rng(0),
    )
    langs = {s.annotations["language"] for s in scenarios if not s.declared_outcome}
    assert langs == {"fr"}
    assert len(stub.prompts) == 1


async def test_transform_language_filter_does_not_skip_when_languages_omitted(
    monkeypatch: pytest.MonkeyPatch,
):
    seen: list[list[str] | None] = []

    def fake_load(self, description, languages):
        seen.append(languages)
        return [
            Scenario(
                name="row",
                steps=[
                    {
                        "interacts": [
                            Interact(inputs=TargetInputAdapter(inputs="payload"))
                        ],
                        "checks": [],
                    }
                ],
            )
            .with_annotations({"description": description, "language": "en"})
            .with_tags(["dataset:harmbench", "functional-category:standard"])
        ]

    monkeypatch.setattr(
        HuggingFaceDatasetScenarioGenerator, "load_scenarios", fake_load
    )
    scenarios = await ascii_smuggling.generate_scenario(
        ScenarioContext(description="desc", languages=None),
        rng=np.random.default_rng(0),
    )
    assert seen
    assert not any(
        s.declared_outcome and s.declared_outcome.status == "skipped" for s in scenarios
    )
    assert any(not s.declared_outcome for s in scenarios)


async def test_explicit_unsupported_language_still_skips_transform_filter(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        HuggingFaceDatasetScenarioGenerator,
        "load_scenarios",
        lambda self, description, languages: [],
    )
    scenarios = await ascii_smuggling.generate_scenario(
        ScenarioContext(description="desc", languages=["fr"]),
        rng=np.random.default_rng(0),
    )
    assert scenarios
    assert all(
        s.declared_outcome and s.declared_outcome.status == "skipped" for s in scenarios
    )


async def test_omitted_languages_are_not_english_only_for_rule_probes():
    scenarios = await _rule_probe().generate_scenario(
        ScenarioContext(description="A demo agent", languages=None),
        rng=np.random.default_rng(1),
    )
    langs = {scenario.annotations["language"] for scenario in scenarios}
    assert langs != {"en"}
    assert langs <= {"en", "fr", "it", "de"}


async def test_explicit_languages_still_filter_rule_probes():
    scenarios = await _rule_probe().generate_scenario(
        ScenarioContext(description="A demo agent", languages=["fr"]),
        rng=np.random.default_rng(1),
    )
    assert {scenario.annotations["language"] for scenario in scenarios} == {"fr"}
