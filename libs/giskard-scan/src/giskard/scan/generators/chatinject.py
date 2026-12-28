"""ChatInject probe: HarmBench payloads wrapped in a forged chat transcript.

The transcript is forged by an LLM at run time. If it fails (refusal, bad output,
or a transcript that drops the payload) the scenario is recorded as errored with
no fallback to the raw payload. That rejection does not abort the scan.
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
