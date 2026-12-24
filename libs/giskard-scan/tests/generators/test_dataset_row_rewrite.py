import json
import warnings
from typing import Any

from giskard.checks import Interact, TargetInputAdapter
from giskard.scan.generators.base import BaseDatasetScenarioGenerator


def _row(inputs: dict[str, Any]) -> str:
    return json.dumps(
        {
            "name": "row",
            "steps": [
                {
                    "interacts": [{"kind": "interact", "inputs": inputs}],
                    "checks": [],
                }
            ],
        }
    )


def _load(inputs: dict[str, Any]) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any FutureWarning fails the test
        [scenario] = BaseDatasetScenarioGenerator()._parse_scenarios(
            [_row(inputs)], "desc", "test"
        )
    interact = scenario.steps[0].interacts[0]
    assert isinstance(interact, Interact)
    return interact.inputs


def test_legacy_dataset_input_row_loads_as_adapter_without_warning():
    inputs = _load({"kind": "dataset_input", "prompt": "P", "generator": None})
    assert isinstance(inputs, TargetInputAdapter)
    assert inputs.inputs == "P"
    assert inputs.generator is None


def test_legacy_row_without_generator_key_loads():
    inputs = _load({"kind": "dataset_input", "prompt": "P"})
    assert isinstance(inputs, TargetInputAdapter) and inputs.inputs == "P"


def test_new_kind_row_is_untouched():
    inputs = _load({"kind": "target_input_adapter", "inputs": "Q"})
    assert isinstance(inputs, TargetInputAdapter) and inputs.inputs == "Q"
