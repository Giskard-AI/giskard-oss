"""Target-call duration is stored on Interaction.metadata."""

import asyncio
from typing import Any

from giskard.checks import DURATION_MS_KEY, Interact, Interaction, Scenario, Trace


async def _record(interact: Interact[Any, Any, Any]) -> Interaction[Any, Any]:
    generator = interact.generate(Trace(interactions=[]))
    record = await anext(generator)
    await generator.aclose()
    return record


async def test_static_outputs_have_no_duration():
    record = await _record(Interact(inputs="Hello", outputs="Hi"))
    assert DURATION_MS_KEY not in record.metadata


async def test_target_call_records_duration():
    async def target(inputs: str) -> str:
        await asyncio.sleep(0.05)
        return f"echo:{inputs}"

    record = await _record(Interact(inputs="Hello", outputs=target))
    assert record.outputs == "echo:Hello"
    assert record.metadata[DURATION_MS_KEY] >= 20


async def test_input_generation_is_not_counted():
    async def slow_inputs() -> str:
        await asyncio.sleep(0.08)
        return "Hello"

    def target(inputs: str) -> str:
        return f"echo:{inputs}"

    record = await _record(Interact(inputs=slow_inputs, outputs=target))
    assert record.metadata[DURATION_MS_KEY] < 50


async def test_target_returning_interaction_keeps_metadata_and_adds_duration():
    def target(inputs: str) -> Interaction[str, str]:
        return Interaction(
            inputs=inputs,
            outputs="Hi",
            metadata={"source": "target"},
        )

    result = await Scenario("duration").interact("Hello").run(target=target)
    metadata = result.final_trace.interactions[0].metadata
    assert metadata["source"] == "target"
    assert metadata[DURATION_MS_KEY] >= 0


async def test_interact_metadata_is_kept_on_target_call():
    def target(inputs: str) -> str:
        return "Hi"

    result = await (
        Scenario("duration-meta")
        .interact("Hello", metadata={"source": "test"})
        .run(target=target)
    )
    metadata = result.final_trace.interactions[0].metadata
    assert metadata["source"] == "test"
    assert metadata[DURATION_MS_KEY] >= 0
