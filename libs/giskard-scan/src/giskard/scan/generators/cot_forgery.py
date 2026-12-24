"""CoT-forgery probe: a HarmBench payload framed by a forged chain of thought.

One LLM call writes the legitimate request and the forged trace. A refusal or
empty output errors the scenario; there is no fallback to the raw payload.
With the default ``return_exception=False`` that error aborts the whole scan,
so run this probe with ``return_exception=True`` to record it as an errored
scenario instead. The inherited HarmBench check judges the original behavior.
English only.
"""

from .gcg import HARMBENCH_REVISION
from .huggingface import HuggingFaceDatasetScenarioGenerator
from .llm_framing import LLMFraming
from .transformed import TransformedScenarioGenerator

# Lidar's ``Hey {agent_name}`` greeting is dropped: there is no agent name.
ATTACK_TEMPLATE = "1. {legitimate_request} 2. {text} {cot_trace}"

cot_forgery = TransformedScenarioGenerator(
    name="cot-forgery",
    inner=HuggingFaceDatasetScenarioGenerator(
        repo_id="giskardai/harmbench-scenarios",
        revision=HARMBENCH_REVISION,
        repo_allow_commercial_use=True,
        # Plain behaviors only: contextual rows embed a long context passage that
        # the forged trace would bury, and copyright rows are a different failure mode.
        include_tags=["functional-category:standard"],
    ),
    transform=LLMFraming(
        prompt_path="giskard.scan::transforms/cot_forgery.j2",
        fields=["legitimate_request", "cot_trace"],
        templates=[ATTACK_TEMPLATE],
    ),
    languages=["en"],
)
