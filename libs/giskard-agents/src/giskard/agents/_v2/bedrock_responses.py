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
from openai.types.responses import (
    Response,
    ResponseInputParam,
    ResponseReasoningItem,
    ResponseStreamEvent,
)


def _assistant_items(message: dict[str, Any]) -> list[dict[str, Any]]:
    text = message.get("content") or ""
    calls = [
        {
            "type": "function_call",
            "call_id": call["id"],
            "name": call["function"]["name"],
            "arguments": call["function"]["arguments"],
        }
        for call in message.get("tool_calls") or []
    ]
    layout = (message.get("extra_content") or {}).get("bedrock_responses")
    if not layout:
        if text or not calls:
            calls.insert(0, {"role": "assistant", "content": text})
        return calls

    # Only reasoning comes from provider metadata. Rebuild the other items
    # from the actual chat history, never from arbitrary saved items.
    items: list[dict[str, Any]] = []
    offset = index = 0
    for part in layout:
        if part["type"] == "reasoning":
            reasoning = ResponseReasoningItem.model_validate(part)
            items.append(
                reasoning.model_dump(
                    include=set(ResponseReasoningItem.model_fields), exclude_none=True
                )
            )
        elif part["type"] == "message" and 0 <= part["length"] <= len(text) - offset:
            end = offset + part["length"]
            items.append({"role": "assistant", "content": text[offset:end]})
            offset = end
        elif part["type"] == "function_call" and index < len(calls):
            items.append(calls[index])
            index += 1
        else:
            raise ValueError("Invalid Bedrock Responses replay data")
    if index != len(calls) or offset != len(text):
        raise ValueError("Bedrock Responses replay does not match assistant history")
    return items


def _input(messages: list[dict[str, Any]]) -> ResponseInputParam:
    items: list[dict[str, Any]] = []
    for message in messages:
        role, content = message["role"], message.get("content")
        if role == "assistant":
            items.extend(_assistant_items(message))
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
        if role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message["tool_call_id"],
                    "output": content,
                }
            )
        else:
            items.append({"role": role, "content": content})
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
    # Request opaque state on hosted GPT models, leaving GPT OSS unchanged.
    if "openai.gpt-" in params.model_id and "openai.gpt-oss-" not in params.model_id:
        options["include"] = ["reasoning.encrypted_content"]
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


def _usage(response: Response) -> dict[str, Any] | None:
    usage = response.usage
    if not usage:
        return None
    counts: dict[str, Any] = {
        "prompt_tokens": usage.input_tokens,
        "completion_tokens": usage.output_tokens,
        "total_tokens": usage.total_tokens,
    }
    if usage.input_tokens_details:
        counts["prompt_tokens_details"] = usage.input_tokens_details.model_dump(
            exclude_none=True
        )
    if usage.output_tokens_details:
        counts["completion_tokens_details"] = usage.output_tokens_details.model_dump(
            exclude_none=True
        )
    return counts


def _finish(response: Response) -> str:
    if response.error or response.status not in ("completed", "incomplete"):
        raise ProviderError(
            f"Bedrock Responses inference failed ({response.status})",
            provider_name="bedrock",
        )
    if response.status == "incomplete":
        reason = response.incomplete_details and response.incomplete_details.reason
        if reason == "content_filter":
            return "content_filter"
        if reason == "max_output_tokens":
            return "length"
        raise ProviderError(
            f"Bedrock Responses inference incomplete ({reason})",
            provider_name="bedrock",
        )
    return "stop"


def _choice(response: Response) -> dict[str, Any]:
    finish = _finish(response)
    calls = []
    refusals = []
    layout = []
    for item in response.output:
        if item.type == "reasoning":
            layout.append(item.model_dump(exclude_none=True))
        elif item.type == "message":
            length = 0
            for part in item.content:
                if part.type == "refusal":
                    refusals.append(part.refusal)
                else:
                    length += len(part.text)
            layout.append({"type": "message", "length": length})
        elif item.type == "function_call" and finish == "stop":
            if item.status in ("incomplete", "in_progress"):
                raise ProviderError(
                    "Bedrock Responses tool call incomplete", provider_name="bedrock"
                )
            calls.append(
                {
                    "id": item.call_id,
                    "type": "function",
                    "function": {"name": item.name, "arguments": item.arguments},
                }
            )
            layout.append({"type": "function_call"})
    if calls and refusals:
        raise ProviderError(
            "Bedrock Responses refused a tool turn", provider_name="bedrock"
        )
    message: dict[str, Any] = {
        "role": "assistant",
        "content": response.output_text or None,
        "refusal": "".join(refusals) or None,
        "tool_calls": calls or None,
    }
    if any(part["type"] == "reasoning" for part in layout):
        message["extra_content"] = {"bedrock_responses": layout}
    return {
        "index": 0,
        "finish_reason": "tool_calls" if calls else finish,
        "message": message,
    }


def _completion(response: Response) -> ChatCompletion:
    return ChatCompletion.model_validate(
        {
            "id": response.id,
            "created": int(response.created_at),
            "model": response.model,
            "object": "chat.completion",
            "choices": [_choice(response)],
            "usage": _usage(response),
        }
    )


async def _chunks(
    stream: AsyncStream[ResponseStreamEvent], model: str
) -> AsyncIterator[ChatCompletionChunk]:
    response_id, created = "", 0
    streamed_text = ""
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
                streamed_text += event.delta
            elif (
                event.type == "response.completed"
                or event.type == "response.incomplete"
            ):
                # The terminal output is authoritative even when a function
                # had no argument deltas. Never release a partial call batch.
                if event.type != f"response.{event.response.status}":
                    raise ProviderError(
                        "Conflicting Bedrock Responses stream status",
                        provider_name="bedrock",
                    )
                choice = _choice(event.response)
                finish = choice["finish_reason"]
                usage = _usage(event.response)
                delta = choice["message"]
                for index, call in enumerate(delta["tool_calls"] or []):
                    call["index"] = index
                text = delta["content"] or ""
                if not text.startswith(streamed_text):
                    raise ProviderError(
                        "Bedrock Responses text changed during streaming",
                        provider_name="bedrock",
                    )
                delta["content"] = text[len(streamed_text) :] or None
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
