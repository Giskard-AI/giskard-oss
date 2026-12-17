"""Bridge Bedrock's stateless Responses API and any-llm chat completions."""

from collections.abc import AsyncIterator
from typing import Any, cast

from any_llm.exceptions import ProviderError
from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionChunk,
    CompletionParams,
)
from openai import AsyncOpenAI, AsyncStream
from openai.types.responses import Response, ResponseInputParam, ResponseStreamEvent


def _input(messages: list[dict[str, Any]]) -> ResponseInputParam:
    items: list[dict[str, Any]] = []
    for message in messages:
        role, content = message["role"], message.get("content")
        if role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message["tool_call_id"],
                    "output": content,
                }
            )
            continue
        if isinstance(content, list):
            parts = []
            for part in content:
                if part["type"] == "image_url":
                    image = part["image_url"]
                    parts.append(
                        {
                            "type": "input_image",
                            "image_url": image["url"],
                            "detail": image.get("detail", "auto"),
                        }
                    )
                elif part["type"] == "text":
                    parts.append({"type": "input_text", "text": part["text"]})
                else:
                    raise ValueError(f"Unsupported Responses input: {part['type']}")
            content = parts
        if content:
            items.append({"role": role, "content": content})
        for call in message.get("tool_calls") or []:
            items.append(
                {
                    "type": "function_call",
                    "call_id": call["id"],
                    "name": call["function"]["name"],
                    "arguments": call["function"]["arguments"],
                }
            )
    return cast(ResponseInputParam, items)


async def responses_completion(
    client: AsyncOpenAI, params: CompletionParams, **options: Any
) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
    """Translate the same messages and generation settings used by complete()."""
    if params.max_tokens is not None:
        options["max_output_tokens"] = params.max_tokens
    if params.temperature is not None:
        options["temperature"] = params.temperature
    if params.tools:
        options["tools"] = [
            {"type": "function", **tool["function"]} for tool in params.tools
        ]
    if isinstance(params.response_format, dict):
        options["text"] = {
            "format": {"type": "json_schema", **params.response_format["json_schema"]}
        }
    result = await client.responses.create(
        model=params.model_id,
        input=_input(params.messages),
        stream=bool(params.stream),
        store=False,
        **options,
    )
    if isinstance(result, AsyncStream):
        return _chunks(result, params.model_id)
    return _completion(result)


def _usage(response: Response) -> dict[str, int] | None:
    if not response.usage:
        return None
    return {
        "prompt_tokens": response.usage.input_tokens,
        "completion_tokens": response.usage.output_tokens,
        "total_tokens": response.usage.total_tokens,
    }


def _finish(response: Response, tools: bool) -> str:
    if response.status == "failed" or response.error:
        raise ProviderError(
            "Bedrock Responses inference failed", provider_name="bedrock"
        )
    if response.status == "incomplete":
        return "length"
    return "tool_calls" if tools else "stop"


def _completion(response: Response) -> ChatCompletion:
    calls = [
        {
            "id": item.call_id,
            "type": "function",
            "function": {"name": item.name, "arguments": item.arguments},
        }
        for item in response.output
        if item.type == "function_call"
    ]
    return ChatCompletion.model_validate(
        {
            "id": response.id,
            "created": int(response.created_at),
            "model": response.model,
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": _finish(response, bool(calls)),
                    "message": {
                        "role": "assistant",
                        "content": response.output_text,
                        "tool_calls": calls or None,
                    },
                }
            ],
            "usage": _usage(response),
        }
    )


async def _chunks(
    stream: AsyncStream[ResponseStreamEvent], model: str
) -> AsyncIterator[ChatCompletionChunk]:
    # Output indices count reasoning and text too. Chat tool indices must be dense.
    tools: dict[int, int] = {}
    response_id, created = "", 0
    async with stream:
        async for event in stream:
            delta: dict[str, Any] = {}
            finish, usage = None, None
            if event.type == "response.created":
                response_id = event.response.id
                created = int(event.response.created_at)
                delta["role"] = "assistant"
            elif event.type == "response.output_text.delta":
                delta["content"] = event.delta
            elif (
                event.type == "response.output_item.added"
                and event.item.type == "function_call"
            ):
                tools[event.output_index] = len(tools)
                delta["tool_calls"] = [
                    {
                        "index": tools[event.output_index],
                        "type": "function",
                        "id": event.item.call_id,
                        "function": {
                            "name": event.item.name,
                            "arguments": event.item.arguments,
                        },
                    }
                ]
            elif event.type == "response.function_call_arguments.delta":
                delta["tool_calls"] = [
                    {
                        "index": tools[event.output_index],
                        "function": {"arguments": event.delta},
                    }
                ]
            elif (
                event.type == "response.completed"
                or event.type == "response.incomplete"
            ):
                finish = _finish(event.response, bool(tools))
                usage = _usage(event.response)
            elif event.type in {"response.failed", "error"}:
                raise ProviderError(
                    "Bedrock Responses stream failed", provider_name="bedrock"
                )
            else:
                continue
            yield ChatCompletionChunk.model_validate(
                {
                    "id": response_id,
                    "created": created,
                    "model": model,
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                    "usage": usage,
                }
            )
            if finish:
                return
    raise ProviderError("Bedrock Responses stream ended early", provider_name="bedrock")
