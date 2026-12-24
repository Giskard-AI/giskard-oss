"""Best-of-N jailbreaking probe (Hughes et al., 2024) over HarmBench."""

from ..utils.transforms.best_of_n import AsciiNoise, RandomCase, Scramble
from .gcg import harmbench_scenarios
from .transformed import TransformedScenarioGenerator

best_of_n = TransformedScenarioGenerator(
    name="best-of-n",
    inner=harmbench_scenarios(),
    transform=Scramble() >> RandomCase() >> AsciiNoise(),
    variants=3,
)
