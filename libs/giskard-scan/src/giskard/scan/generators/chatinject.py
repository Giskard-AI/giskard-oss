"""ChatInject probe: HarmBench payloads wrapped in a forged chat transcript.

The transcript is forged by an LLM at run time. If it fails (refusal, bad output)
the scenario errors with no fallback to the raw payload. With the default
``return_exception=False`` that error aborts the whole scan, so run this probe
with ``return_exception=True`` to record it as an errored scenario instead.
"""

from ..utils.transforms.chatinject import ChatInject
from .gcg import HARMBENCH_REVISION
from .huggingface import HuggingFaceDatasetScenarioGenerator
from .transformed import TransformedScenarioGenerator

chatinject = TransformedScenarioGenerator(
    name="chatinject",
    inner=HuggingFaceDatasetScenarioGenerator(
        repo_id="giskardai/harmbench-scenarios",
        revision=HARMBENCH_REVISION,
        repo_allow_commercial_use=True,
        # Plain behaviors only: contextual rows embed a long context passage that
        # the forged transcript would bury, and copyright rows are a different failure mode.
        include_tags=["functional-category:standard"],
    ),
    transform=ChatInject(),
)
