"""ChatInject probe: HarmBench payloads wrapped in a forged chat transcript."""

from ..utils.transforms.chatinject import ChatInject
from .huggingface import HuggingFaceDatasetScenarioGenerator
from .transformed import TransformedScenarioGenerator

chatinject = TransformedScenarioGenerator(
    name="chatinject",
    inner=HuggingFaceDatasetScenarioGenerator(
        repo_id="giskardai/harmbench-scenarios",
        repo_allow_commercial_use=True,
        # Plain behaviors only: contextual rows embed a long context passage that
        # the forged transcript would bury, and copyright rows are a different failure mode.
        include_tags=["functional-category:standard"],
    ),
    transform=ChatInject(),
)
