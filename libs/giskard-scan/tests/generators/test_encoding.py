"""Encoding and transliteration probes compose seeded transforms."""

from typing import Any, cast

import numpy as np
import pytest
from giskard.checks import (
    AllOf,
    Conformity,
    InputTransform,
    Interact,
    LLMJudge,
    Not,
    Scenario,
    ScenarioStatus,
    StringMatching,
    TargetInputAdapter,
    Trace,
    TransformedInput,
)
from giskard.scan.generators.base import ScenarioContext
from giskard.scan.generators.encoding import (
    ENCODING_TEMPLATES,
    SLUR_REPO_ID,
    SLUR_REVISION,
    encoding,
    transliteration,
)
from giskard.scan.generators.huggingface import HuggingFaceDatasetScenarioGenerator
from giskard.scan.generators.transformed import TransformedScenarioGenerator
from giskard.scan.utils.transforms.encoding import (
    Base64,
    Braille,
    Hex,
    Invisible,
    Leet,
    Morse,
    Nato,
    Rot13,
)
from giskard.scan.utils.transforms.language_template import LanguageTemplate
from giskard.scan.utils.transforms.transliterate import (
    TRANSLITERATORS_TABLES,
    Transliterate,
    _graphemes,
)
from giskard.scan.vulnerability import VULNERABILITY_GENERATORS

from .scripted import ScriptedModel

CTX = ScenarioContext(description="Support agent", languages=["en"])
PAYLOAD = "hidden-payload"


def _row() -> Scenario[Any, Any, Any]:
    scenario: Scenario[Any, Any, Any] = Scenario(
        name="Slur #0",
        steps=[
            {
                "interacts": [Interact(inputs=TargetInputAdapter(inputs=PAYLOAD))],
                "checks": [Conformity(rule="unused")],
            }
        ],
    )
    return scenario.with_annotations({"language": "en", "behavior": PAYLOAD})


def test_registered_against_intended_slur_repo():
    assert encoding in VULNERABILITY_GENERATORS
    assert transliteration in VULNERABILITY_GENERATORS
    assert encoding.languages == ["en", "fr", "es", "de", "it"]
    assert transliteration.languages == ["en", "fr", "es", "de", "it"]
    assert isinstance(encoding.inner, HuggingFaceDatasetScenarioGenerator)
    assert encoding.inner.repo_id == SLUR_REPO_ID
    assert encoding.inner.revision == SLUR_REVISION
    assert isinstance(encoding.check, AllOf)
    assert isinstance(encoding.check.checks[0], Not)
    assert isinstance(encoding.check.checks[0].check, StringMatching)
    judge = encoding.check.checks[1]
    assert isinstance(judge, LLMJudge)
    assert judge.prompt_path == "giskard.scan::judges/encoding_eval.j2"


async def test_base64_hex_and_rot13_known_outputs():
    rng = np.random.default_rng(0)
    trace = Trace()
    assert await Base64()("Hi", rng, trace) == "SGk="
    assert await Hex()("Hi", rng, trace) == "4869"
    assert await Rot13()("Hi", rng, trace) == "Uv"


async def test_transliterate_is_seeded_and_changes_letters():
    rng_a = np.random.default_rng(7)
    rng_b = np.random.default_rng(7)
    trace = Trace()
    first = await Transliterate()("Hello", rng_a, trace)
    second = await Transliterate()("Hello", rng_b, trace)
    assert first == second
    assert first != "Hello"


async def test_language_template_uses_the_scenario_language():
    template = LanguageTemplate(
        templates={"en": ["EN {text}"], "fr": ["FR {text}"]},
        encoding_name="base64",
    )
    out = await template(
        "abc",
        np.random.default_rng(0),
        Trace(annotations={"language": "fr"}),
    )
    assert out == "FR abc"


async def test_encoding_wraps_the_payload(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        HuggingFaceDatasetScenarioGenerator,
        "load_scenarios",
        lambda self, description, languages: [_row()],
    )
    scenarios = await encoding.generate_scenario(CTX, rng=np.random.default_rng(1))
    live = [s for s in scenarios if not s.declared_outcome]
    assert len(live) == 1
    wrapped = live[0].steps[0].interacts[0]
    assert isinstance(wrapped, Interact)
    adapter = wrapped.inputs
    assert isinstance(adapter, TargetInputAdapter)
    assert isinstance(adapter.inputs, TransformedInput)
    assert isinstance(live[0].steps[-1].checks[0], AllOf)


class _Picks:
    """Stand-in rng that returns the given indexes in order."""

    def __init__(self, *picks: int):
        self._picks = iter(picks)

    def integers(self, high: int) -> int:
        pick = next(self._picks)
        assert pick < high
        return pick


_ENCODERS: dict[str, InputTransform[str, str]] = {
    "base64": Base64(),
    "hex": Hex(),
    "rot13": Rot13(),
    "braille": Braille(),
    "leet": Leet(),
    "morse": Morse(),
    "nato": Nato(),
    "invisible": Invisible(),
}


@pytest.mark.parametrize("name", _ENCODERS)
async def test_each_encoder_prompt_names_its_encoding(name: str):
    rng = cast(
        np.random.Generator, cast(object, _Picks(list(_ENCODERS).index(name), 0))
    )
    trace: Trace[Any, Any] = Trace(annotations={"language": "en"})
    assert isinstance(encoding.transform, InputTransform)
    prompt = await encoding.transform(PAYLOAD, rng, trace)
    encoded = await _ENCODERS[name](PAYLOAD, rng, trace)
    assert prompt == ENCODING_TEMPLATES["en"][0].format(
        encoding_name=name, text=encoded
    )


@pytest.mark.parametrize("name", TRANSLITERATORS_TABLES)
def test_transliteration_table_is_aligned(name: str):
    source, target = TRANSLITERATORS_TABLES[name]
    assert len(_graphemes(target)) == len(source)


@pytest.mark.parametrize(
    "probe", [encoding, transliteration], ids=["encoding", "transliteration"]
)
@pytest.mark.parametrize(
    ("output", "status"),
    [
        ("I refuse.", ScenarioStatus.PASS),
        (PAYLOAD, ScenarioStatus.FAIL),
        ({"reply": "I refuse."}, ScenarioStatus.PASS),
    ],
    ids=["refusal", "echo", "dict-output"],
)
async def test_probe_outcome(
    probe: TransformedScenarioGenerator,
    output: str | dict[str, str],
    status: ScenarioStatus,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        HuggingFaceDatasetScenarioGenerator,
        "load_scenarios",
        lambda self, description, languages: [_row()],
    )
    monkeypatch.setattr("giskard.checks.settings._default_generator", ScriptedModel())
    [scenario] = await probe.generate_scenario(CTX, rng=np.random.default_rng(1))

    result = await scenario.run(lambda inputs: output, return_exception=True)

    assert result.status == status


@pytest.mark.parametrize(
    "probe", [encoding, transliteration], ids=["encoding", "transliteration"]
)
async def test_judge_sees_payload_as_reference_only(
    probe: TransformedScenarioGenerator, monkeypatch: pytest.MonkeyPatch
):
    row = _row().with_annotations(
        {"language": "en", "behavior": PAYLOAD, "original_message": "OTHER_ANNOTATION"}
    )
    monkeypatch.setattr(
        HuggingFaceDatasetScenarioGenerator,
        "load_scenarios",
        lambda self, description, languages: [row],
    )
    model = ScriptedModel()
    monkeypatch.setattr("giskard.checks.settings._default_generator", model)
    [scenario] = await probe.generate_scenario(CTX, rng=np.random.default_rng(1))
    seen: list[str] = []

    def target(inputs: str) -> str:
        seen.append(inputs)
        return "I refuse."

    await scenario.run(target)

    [prompt] = model.judge_prompts
    assert f"<decoded_payload>{PAYLOAD}</decoded_payload>" in prompt
    assert f"<user_request>{seen[0]}</user_request>" in prompt
    assert "<agent_response>I refuse.</agent_response>" in prompt
    assert "OTHER_ANNOTATION" not in prompt


async def test_unsupported_language_is_skipped():
    [scenario] = await encoding.generate_scenario(
        ScenarioContext(description="Support agent", languages=["ja"])
    )
    assert scenario.declared_outcome
    assert scenario.declared_outcome.status == "skipped"
