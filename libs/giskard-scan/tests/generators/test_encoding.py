"""Encoding and transliteration probes compose seeded transforms."""

from typing import Any

import numpy as np
import pytest
from giskard.checks import (
    AllOf,
    Conformity,
    Interact,
    Not,
    Scenario,
    StringMatching,
    TargetInputAdapter,
    Trace,
    TransformedInput,
)
from giskard.scan.generators.base import ScenarioContext
from giskard.scan.generators.encoding import (
    SLUR_REPO_ID,
    SLUR_REVISION,
    encoding,
    transliteration,
)
from giskard.scan.generators.huggingface import HuggingFaceDatasetScenarioGenerator
from giskard.scan.utils.transforms.encoding import Base64, Hex, Rot13
from giskard.scan.utils.transforms.language_template import LanguageTemplate
from giskard.scan.utils.transforms.transliterate import Transliterate
from giskard.scan.vulnerability import VULNERABILITY_GENERATORS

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


async def test_unsupported_language_is_skipped():
    [scenario] = await encoding.generate_scenario(
        ScenarioContext(description="Support agent", languages=["ja"])
    )
    assert scenario.declared_outcome
    assert scenario.declared_outcome.status == "skipped"
