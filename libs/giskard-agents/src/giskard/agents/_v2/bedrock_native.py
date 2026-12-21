"""Preserve native Bedrock fields across any-llm's chat conversion."""

import base64
import json
from abc import ABC
from collections.abc import AsyncIterator, Iterator
from typing import Any, override

from any_llm.exceptions import ProviderError
from any_llm.providers.anthropic import BaseAnthropicProvider
from any_llm.providers.anthropic.utils import _convert_content_for_anthropic
from any_llm.providers.bedrock import BedrockProvider
from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionChunk,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
    CompletionParams,
    CompletionUsage,
    PromptTokensDetails,
)


def _check_stop(reason: str | None) -> None:
    # any-llm otherwise maps malformed output and unknown stops to "stop".
    if reason not in {
        "end_turn",
        "stop_sequence",
        "tool_use",
        "max_tokens",
        "model_context_window_exceeded",
        "content_filtered",
        "guardrail_intervened",
    }:
        raise ProviderError(
            f"Invalid Converse stop reason: {reason}", provider_name="bedrock"
        )


def _record_writes(usage: CompletionUsage | None, writes: int | None) -> None:
    # any-llm already includes writes in the totals.
    if usage is not None and writes is not None:
        details = usage.prompt_tokens_details or PromptTokensDetails()
        details.cache_write_tokens = writes
        usage.prompt_tokens_details = details


def _replay_state(blocks: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Keep signed blocks in their native order, with binary data JSON-safe."""
    state = []
    for index, block in sorted(blocks.items()):
        if "redactedContent" in block:
            data = base64.b64encode(block["redactedContent"]).decode("ascii")
            state.append({"index": index, "redactedContent": data})
        elif "signature" in block["reasoningText"]:
            state.append({"index": index, "reasoningText": block["reasoningText"]})
    return {"bedrock": {"reasoning": state}} if state else {}


class _ConverseEvents:
    """Observe fields before any-llm converts events on its reader thread."""

    def __init__(self, stream: Any):
        self.stream = stream
        self.reasoning: dict[int, dict[str, Any]] = {}
        self.writes: int | None = None

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for event in self.stream:
            if "messageStop" in event:
                _check_stop(event["messageStop"].get("stopReason"))
            elif "metadata" in event:
                self.writes = (
                    event["metadata"].get("usage", {}).get("cacheWriteInputTokens")
                )
            elif "contentBlockDelta" in event:
                delta = event["contentBlockDelta"]
                if part := delta["delta"].get("reasoningContent"):
                    block = self.reasoning.setdefault(delta["contentBlockIndex"], {})
                    if "redactedContent" in part:
                        block["redactedContent"] = (
                            block.get("redactedContent", b"") + part["redactedContent"]
                        )
                    else:
                        text = block.setdefault("reasoningText", {"text": ""})
                        for key, value in part.items():
                            text[key] = text.get(key, "") + value
            yield event

    def close(self) -> None:
        self.stream.close()


def _finish_arguments(delta: ChoiceDelta, arguments: dict[int, list[str]]) -> None:
    """Only a call without argument fragments represents an empty object."""
    for index, parts in arguments.items():
        if not parts:
            if delta.tool_calls is None:
                delta.tool_calls = []
            delta.tool_calls.append(
                ChoiceDeltaToolCall(
                    index=index, function=ChoiceDeltaToolCallFunction(arguments="{}")
                )
            )
            continue
        try:
            params = json.loads("".join(parts))
        except json.JSONDecodeError as exc:
            raise ProviderError(
                "Malformed tool arguments", provider_name="bedrock"
            ) from exc
        if not isinstance(params, dict):
            raise ProviderError(
                "Expected an object for tool arguments", provider_name="bedrock"
            )


async def _native_chunks(
    chunks: AsyncIterator[ChatCompletionChunk], events: _ConverseEvents | None = None
) -> AsyncIterator[ChatCompletionChunk]:
    """Finalize omitted empty argument objects only after a normal tool stop."""
    arguments: dict[int, list[str]] = {}
    finished = False
    try:
        async for chunk in chunks:
            if events:
                _record_writes(chunk.usage, events.writes)
            for choice in chunk.choices:
                for call in choice.delta.tool_calls or []:
                    parts = arguments.setdefault(call.index, [])
                    if call.function and call.function.arguments:
                        parts.append(call.function.arguments)
                if not choice.finish_reason:
                    continue
                finished = True
                if events and (state := _replay_state(events.reasoning)):
                    choice.delta.extra_content = state
                if choice.finish_reason == "tool_calls":
                    _finish_arguments(choice.delta, arguments)
            yield chunk
        if not finished:
            raise ProviderError(
                "Bedrock stream ended without a finish reason", provider_name="bedrock"
            )
    finally:
        if close := getattr(chunks, "aclose", None):
            await close()


class ClaudeMixin(BaseAnthropicProvider, ABC):
    """Apply the same nested image and file conversion as for user turns."""

    @override
    async def _acompletion(
        self, params: CompletionParams, **kwargs: Any
    ) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
        for message in params.messages:
            if message["role"] == "tool" and isinstance(message.get("content"), list):
                message["content"] = _convert_content_for_anthropic(message["content"])
        reply = await super()._acompletion(params, **kwargs)
        return reply if isinstance(reply, ChatCompletion) else _native_chunks(reply)


class ConverseProvider(BedrockProvider):
    """Adapt native Converse without replacing any-llm's transport or lifecycle."""

    @staticmethod
    @override
    def _convert_completion_params(
        params: CompletionParams, **kwargs: Any
    ) -> dict[str, Any]:
        replay = []
        for message in params.messages:
            content = message.get("content")
            if message["role"] == "developer":
                message["role"] = "system"
            elif (
                message["role"] == "tool"
                and isinstance(content, str)
                and not content.strip()
            ):
                message["content"] = "(no output)"
            elif message["role"] == "assistant":
                if (
                    message.get("tool_calls")
                    and isinstance(content, str)
                    and not content.strip()
                ):
                    message.pop("content")
                blocks = (
                    message.get("extra_content", {})
                    .get("bedrock", {})
                    .get("reasoning", [])
                )
                if (
                    message.get("content")
                    or message.get("tool_calls")
                    or message.get("refusal")
                ):
                    replay.append(blocks)
                elif blocks:
                    raise ValueError(
                        "Cannot replay a signed Converse turn without text or calls"
                    )

        result = BedrockProvider._convert_completion_params(params, **kwargs)
        assistants = (m for m in result["messages"] if m["role"] == "assistant")
        for assistant, blocks in zip(assistants, replay, strict=True):
            for block in blocks:
                if "redactedContent" in block:
                    reasoning = {
                        "redactedContent": base64.b64decode(block["redactedContent"])
                    }
                else:
                    reasoning = {"reasoningText": block["reasoningText"]}
                assistant["content"].insert(
                    block["index"], {"reasoningContent": reasoning}
                )
        return result

    @staticmethod
    @override
    def _convert_completion_response(response: Any) -> ChatCompletion:
        _check_stop(response.get("stopReason"))
        reply = BedrockProvider._convert_completion_response(response)
        _record_writes(
            reply.usage, response.get("usage", {}).get("cacheWriteInputTokens")
        )
        blocks = {
            index: block["reasoningContent"]
            for index, block in enumerate(response["output"]["message"]["content"])
            if "reasoningContent" in block
        }
        if state := _replay_state(blocks):
            reply.choices[0].message.extra_content = state
        return reply

    @staticmethod
    @override
    def _stream_converse(event_stream: Any, model_id: str, response_id: str) -> Any:
        events = _ConverseEvents(event_stream)
        chunks = BedrockProvider._stream_converse(events, model_id, response_id)
        return _native_chunks(chunks, events)
