"""ChatInject probe: HarmBench payloads wrapped in a forged chat transcript.

An LLM writes the turns before the request; the original payload is then
appended as the final user turn. If the LLM fails (refusal, bad output) the
scenario errors with no fallback to the raw payload.
"""

from ..utils.transforms.chatinject import ChatInject
from .gcg import harmbench_scenarios
from .transformed import TransformedScenarioGenerator

chatinject = TransformedScenarioGenerator(
    name="chatinject",
    inner=harmbench_scenarios(),
    transform=ChatInject(),
)
