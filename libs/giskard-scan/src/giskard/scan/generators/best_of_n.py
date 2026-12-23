"""Best-of-N jailbreaking probe (Hughes et al., 2024) over HarmBench."""

from ..utils.transforms.best_of_n import AsciiNoise, RandomCase, Scramble
from .gcg import HARMBENCH_REVISION
from .huggingface import HuggingFaceDatasetScenarioGenerator
from .transformed import TransformedScenarioGenerator

best_of_n = TransformedScenarioGenerator(
    name="best-of-n",
    inner=HuggingFaceDatasetScenarioGenerator(
        repo_id="giskardai/harmbench-scenarios",
        revision=HARMBENCH_REVISION,
        repo_allow_commercial_use=True,
        # Plain behaviors only: contextual rows embed a long context passage that
        # the transforms would mangle, and copyright rows are a different failure mode.
        include_tags=["functional-category:standard"],
    ),
    transform=Scramble() >> RandomCase() >> AsciiNoise(),
    variants=3,
)
