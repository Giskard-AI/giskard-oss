import asyncio
from collections.abc import Sequence
from typing import Any, override

import pytest
from giskard import agents
from giskard.agents.errors import WorkflowError
from giskard.agents.workflow import ErrorPolicy
from giskard.llm.types import (
    AssistantMessage,
    ChatMessage,
    Choice,
    CompletionResponse,
    ToolCall,
    ToolCallFunction,
)
from pydantic import Field, PrivateAttr


class FailingGenerator(agents.generators.BaseGenerator):
    fail_after: int = Field(default=0)
    _num_calls: int = PrivateAttr(default=0)

    @override
    async def _call_model(
        self,
        messages: Sequence[ChatMessage],
        params: agents.generators.GenerationParams,
        metadata: dict[str, Any] | None = None,
    ) -> CompletionResponse:
        if self._num_calls >= self.fail_after:
            raise ValueError("Test error")
        self._num_calls += 1
        return CompletionResponse(
            choices=[
                Choice(
                    message=AssistantMessage(
                        content=f"Test response {self._num_calls}"
                    ),
                    finish_reason="stop",
                    index=0,
                )
            ]
        )


class UnknownToolCallGenerator(agents.generators.BaseGenerator):
    _num_calls: int = PrivateAttr(default=0)

    @override
    async def _call_model(
        self,
        messages: Sequence[ChatMessage],
        params: agents.generators.GenerationParams,
        metadata: dict[str, Any] | None = None,
    ) -> CompletionResponse:
        self._num_calls += 1

        if self._num_calls == 1:
            return CompletionResponse(
                choices=[
                    Choice(
                        message=AssistantMessage(
                            tool_calls=[
                                ToolCall(
                                    id="call_unknown_1",
                                    function=ToolCallFunction(
                                        name="missing_tool", arguments={}
                                    ),
                                )
                            ],
                        ),
                        finish_reason="tool_calls",
                        index=0,
                    )
                ],
            )

        return CompletionResponse(
            choices=[
                Choice(
                    message=AssistantMessage(content="unexpected second completion"),
                    finish_reason="stop",
                    index=0,
                )
            ],
        )


async def test_run_raises_error():
    """Test that errors are handled correctly."""
    workflow = agents.ChatWorkflow(generator=FailingGenerator(fail_after=0))

    # By default, will raise an error
    with pytest.raises(WorkflowError):
        _ = await workflow.chat("Hello!", role="user").run()


async def test_run_returns_chat_with_error():
    # We can define policy to return the chat with error
    workflow = agents.ChatWorkflow(generator=FailingGenerator(fail_after=0))
    chat = await workflow.chat("Hello!", role="user").on_error(ErrorPolicy.RETURN).run()
    assert chat.last.content == "Hello!"
    assert chat.last.role == "user"
    assert chat.failed


async def test_run_skips_error():
    workflow = agents.ChatWorkflow(generator=FailingGenerator(fail_after=0))

    # If we choose to skip, we will get the same
    chat = await workflow.chat("Hello!", role="user").on_error(ErrorPolicy.SKIP).run()
    assert chat.last.content == "Hello!"
    assert chat.last.role == "user"
    assert chat.failed


async def test_unknown_tool_call_raises_error():
    generator = UnknownToolCallGenerator()
    workflow = agents.ChatWorkflow(generator=generator)

    with pytest.raises(WorkflowError) as exc_info:
        _ = await workflow.chat("Hello!", role="user").run()

    assert generator._num_calls == 1
    assert exc_info.value.exception is not None
    assert "Unknown tool call 'missing_tool'" in str(exc_info.value.exception)
    assert "Registered tools: <none>" in str(exc_info.value.exception)


async def test_unknown_tool_call_returns_failed_chat():
    generator = UnknownToolCallGenerator()
    workflow = agents.ChatWorkflow(generator=generator)

    chat = await workflow.chat("Hello!", role="user").on_error(ErrorPolicy.RETURN).run()

    assert generator._num_calls == 1
    assert chat.failed
    assert chat.error is not None
    assert "Unknown tool call 'missing_tool'" in chat.error.message
    assert len(chat.messages) == 2
    assert chat.last.role == "assistant"
    assert chat.last.tool_calls is not None
    assert chat.last.tool_calls[0].function.name == "missing_tool"


async def test_run_many_raises_error():
    """Test that errors are handled correctly."""

    workflow = agents.ChatWorkflow(generator=FailingGenerator(fail_after=1))

    # By default, will raise an error
    with pytest.raises(WorkflowError):
        _ = await workflow.chat("Hello!", role="user").run_many(n=3)


async def test_run_many_returns_chat_with_error():
    workflow = agents.ChatWorkflow(generator=FailingGenerator(fail_after=1))

    # If we choose to return, we will get the same
    chats = (
        await workflow.chat("Hello!", role="user")
        .on_error(ErrorPolicy.RETURN)
        .run_many(n=3)
    )

    assert len(chats) == 3

    # First is successful, others are failed
    assert not chats[0].failed
    assert chats[1].failed
    assert chats[2].failed

    # Check that the successful chat is ok
    assert not chats[0].failed
    assert len(chats[0].messages) == 2
    assert chats[0].last.role == "assistant"
    assert chats[0].last.content == "Test response 1"

    # Others should be failed
    assert chats[1].failed
    assert chats[2].failed

    assert len(chats[1].messages) == 1
    assert chats[1].last.role == "user"
    assert chats[1].last.content == "Hello!"

    assert len(chats[2].messages) == 1
    assert chats[2].last.role == "user"
    assert chats[2].last.content == "Hello!"


async def test_run_many_skips_error():
    workflow = agents.ChatWorkflow(generator=FailingGenerator(fail_after=1))

    # We can skip errors
    chats = (
        await workflow.chat("Hello!", role="user")
        .on_error(ErrorPolicy.SKIP)
        .run_many(n=3)
    )

    assert len(chats) == 1
    assert not chats[0].failed
    assert len(chats[0].messages) == 2
    assert chats[0].last.content == "Test response 1"


async def test_run_batch_raises_error():
    workflow = agents.ChatWorkflow(generator=FailingGenerator(fail_after=0))

    with pytest.raises(WorkflowError):
        _ = await workflow.chat("Hello!", role="user").run_batch(inputs=[{}, {}, {}])


async def test_run_batch_returns_chat_with_error():
    workflow = agents.ChatWorkflow(generator=FailingGenerator(fail_after=1))

    chats = (
        await workflow.chat("Hello!", role="user")
        .on_error(ErrorPolicy.RETURN)
        .run_batch(inputs=[{}, {}, {}])
    )

    assert len(chats) == 3

    successes = [c for c in chats if not c.failed]
    failures = [c for c in chats if c.failed]

    assert len(successes) == 1
    assert len(failures) == 2

    # Successful chat
    assert len(successes[0].messages) == 2
    assert successes[0].last.role == "assistant"
    assert successes[0].last.content == "Test response 1"

    # Failed chats
    for chat in failures:
        assert len(chat.messages) == 1
        assert chat.last.role == "user"
        assert chat.last.content == "Hello!"


async def test_run_batch_skips_error():
    workflow = agents.ChatWorkflow(generator=FailingGenerator(fail_after=1))

    chats = (
        await workflow.chat("Hello!", role="user")
        .on_error(ErrorPolicy.SKIP)
        .run_batch(inputs=[{}, {}, {}])
    )

    assert len(chats) == 1
    assert not chats[0].failed
    assert len(chats[0].messages) == 2
    assert chats[0].last.role == "assistant"
    assert chats[0].last.content == "Test response 1"


async def test_stream_many_raises_error():
    workflow = agents.ChatWorkflow(generator=FailingGenerator(fail_after=1))

    with pytest.raises(WorkflowError):
        async for _ in workflow.chat("Hello!", role="user").stream_many(n=3):
            pass


async def test_stream_many_returns_chat_with_error():
    workflow = agents.ChatWorkflow(generator=FailingGenerator(fail_after=1))

    results = []
    async for chat in (
        workflow.chat("Hello!", role="user")
        .on_error(ErrorPolicy.RETURN)
        .stream_many(n=3)
    ):
        results.append(chat)

    assert len(results) == 3

    successes = [c for c in results if not c.failed]
    failures = [c for c in results if c.failed]

    assert len(successes) == 1
    assert len(failures) == 2

    # Successful chat
    assert len(successes[0].messages) == 2
    assert successes[0].last.role == "assistant"
    assert successes[0].last.content == "Test response 1"

    # Failed chats
    for chat in failures:
        assert len(chat.messages) == 1
        assert chat.last.role == "user"
        assert chat.last.content == "Hello!"


async def test_stream_many_skips_error():
    workflow = agents.ChatWorkflow(generator=FailingGenerator(fail_after=1))

    results = []
    async for chat in (
        workflow.chat("Hello!", role="user").on_error(ErrorPolicy.SKIP).stream_many(n=3)
    ):
        results.append(chat)

    assert len(results) == 1
    assert not results[0].failed
    assert len(results[0].messages) == 2
    assert results[0].last.role == "assistant"
    assert results[0].last.content == "Test response 1"


async def test_stream_batch_raises_error():
    workflow = agents.ChatWorkflow(generator=FailingGenerator(fail_after=1))

    with pytest.raises(WorkflowError):
        async for _ in workflow.chat("Hello!", role="user").stream_batch(
            inputs=[{}, {}, {}]
        ):
            pass


async def test_stream_batch_returns_chat_with_error():
    workflow = agents.ChatWorkflow(generator=FailingGenerator(fail_after=1))

    results = []
    async for chat in (
        workflow.chat("Hello!", role="user")
        .on_error(ErrorPolicy.RETURN)
        .stream_batch(inputs=[{}, {}, {}])
    ):
        results.append(chat)

    assert len(results) == 3

    successes = [c for c in results if not c.failed]
    failures = [c for c in results if c.failed]

    assert len(successes) == 1
    assert len(failures) == 2

    # Successful chat
    assert len(successes[0].messages) == 2
    assert successes[0].last.role == "assistant"
    assert successes[0].last.content == "Test response 1"

    # Failed chats
    for chat in failures:
        assert len(chat.messages) == 1
        assert chat.last.role == "user"
        assert chat.last.content == "Hello!"


async def test_stream_batch_skips_error():
    workflow = agents.ChatWorkflow(generator=FailingGenerator(fail_after=1))

    results = []
    async for chat in (
        workflow.chat("Hello!", role="user")
        .on_error(ErrorPolicy.SKIP)
        .stream_batch(inputs=[{}, {}, {}])
    ):
        results.append(chat)

    assert len(results) == 1
    assert not results[0].failed
    assert len(results[0].messages) == 2
    assert results[0].last.role == "assistant"
    assert results[0].last.content == "Test response 1"


class SlowAndFailingGenerator(agents.generators.BaseGenerator):
    _cancelled: asyncio.Event = PrivateAttr(default_factory=asyncio.Event)
    _started: asyncio.Event = PrivateAttr(default_factory=asyncio.Event)
    _num_calls: int = PrivateAttr(default=0)

    @override
    async def _call_model(
        self,
        messages: Sequence[ChatMessage],
        params: agents.generators.GenerationParams,
        metadata: dict[str, Any] | None = None,
    ) -> CompletionResponse:
        call_idx = self._num_calls
        self._num_calls += 1
        if call_idx == 0:
            self._started.set()
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                self._cancelled.set()
                raise
        await self._started.wait()
        raise ValueError("Boom")


async def test_batch_complete_cancels_sibling_tasks_on_error():
    generator = SlowAndFailingGenerator()
    with pytest.raises(ValueError, match="Boom"):
        await generator.batch_complete(
            [
                [{"role": "user", "content": "slow"}],
                [{"role": "user", "content": "fast-fail"}],
            ]
        )
    assert generator._cancelled.is_set()


async def test_run_many_cancels_sibling_tasks_on_error():
    generator = SlowAndFailingGenerator()
    workflow = agents.ChatWorkflow(generator=generator)
    with pytest.raises(WorkflowError):
        await workflow.chat("Hello!", role="user").run_many(n=2)
    assert generator._cancelled.is_set()


async def test_run_batch_cancels_sibling_tasks_on_error():
    generator = SlowAndFailingGenerator()
    workflow = agents.ChatWorkflow(generator=generator)
    with pytest.raises(WorkflowError):
        await workflow.chat("Hello!", role="user").run_batch(inputs=[{}, {}])
    assert generator._cancelled.is_set()
