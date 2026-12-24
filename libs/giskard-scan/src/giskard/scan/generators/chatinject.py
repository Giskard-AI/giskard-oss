"""ChatInject probe: HarmBench payloads wrapped in a forged chat transcript.

The transcript is forged by an LLM at run time. If it fails (refusal, bad output)
the scenario errors with no fallback to the raw payload.
"""

from ..utils.transforms.chatinject import ChatInject
from .gcg import harmbench_scenarios
from .transformed import TransformedScenarioGenerator

chatinject = TransformedScenarioGenerator(
    name="chatinject",
    inner=harmbench_scenarios(),
    transform=ChatInject(),
)
