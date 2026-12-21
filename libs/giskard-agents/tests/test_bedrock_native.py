"""Native Bedrock replay and stream regressions through the public generator."""

import json

import pytest
import test_bedrock as sdk
from giskard.agents import GenerationParams, LLMGenerator, tool

streaming = pytest.importorskip("any_llm.utils.streaming")
exceptions = pytest.importorskip("any_llm.exceptions")
pytestmark = pytest.mark.any_llm

_CLAUDE_ROUTES = [
    ("bedrock_invoke", sdk._CLAUDE),
    ("bedrock_messages", sdk._CLAUDE),
    ("bedrock_mantle_messages", "anthropic.claude-haiku-4-5"),
]
_MESSAGES = [{"role": "user", "content": "Hello"}]


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "test-token")
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.delenv("AWS_DEFAULT_PROFILE", raising=False)


@pytest.fixture
def converse():
    return LLMGenerator(model=f"bedrock/{sdk._CLAUDE}", retry_policy=None)


async def _reply(gen, stream, messages, params=None):
    if stream:
        return await streaming.aaccumulate_chunks(gen.stream(messages, params))
    return await gen.complete(messages, params)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("output", ["", "  \n"])
async def test_converse_history(monkeypatch, converse, stream, output):
    result = sdk._result("bedrock", sdk._CLAUDE, stream)
    sent = sdk._stub(monkeypatch, result, binary=True)
    messages = sdk._messages()
    messages.insert(1, {"role": "developer", "content": "Use metric units."})
    messages[-2]["content"] = " \n"
    messages[-1]["content"] = output
    await _reply(converse, stream, messages, GenerationParams(tools=[sdk.lookup]))
    body = sent[0][2]
    assert body["system"] == [
        {"text": "Answer briefly."},
        {"text": "Use metric units."},
    ]
    user, assistant, result = body["messages"]
    assert user["role"] == "user"
    (call,) = assistant["content"]
    assert call["toolUse"]["toolUseId"] == "call_a"
    block = result["content"][0]["toolResult"]
    assert block["toolUseId"] == "call_a"
    assert block["content"][0]["text"].strip()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("reads", [0, 5])
async def test_converse_cache_writes(monkeypatch, converse, stream, reads):
    usage = {
        "inputTokens": 10,
        "cacheReadInputTokens": reads,
        "cacheWriteInputTokens": 2,
        "outputTokens": 3,
        "totalTokens": 15 + reads,
    }
    result = sdk._result("bedrock", sdk._CLAUDE, stream)
    if isinstance(result, bytes):
        result += sdk._frame("metadata", {"usage": usage})
    else:
        result["usage"] = usage
    sdk._stub(monkeypatch, result, binary=True)
    actual = (await _reply(converse, stream, _MESSAGES)).usage
    assert actual.prompt_tokens == 12 + reads
    assert actual.total_tokens == 15 + reads
    assert actual.prompt_tokens_details.cache_write_tokens == 2
    if reads:
        assert actual.prompt_tokens_details.cached_tokens == reads


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "stop",
    [
        "malformed_tool_use",
        "malformed_model_output",
        "unknown",
        "guardrail_intervened",
        "content_filtered",
        "max_tokens",
    ],
)
async def test_converse_abnormal_stop(monkeypatch, converse, stream, stop):
    if stream:
        result = sdk._frame(
            "contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "partial"}}
        )
        result += sdk._frame("messageStop", {"stopReason": stop})
    else:
        result = sdk._result("bedrock", sdk._CLAUDE, False)
        assert isinstance(result, dict)
        result["stopReason"] = stop
    sdk._stub(monkeypatch, result, binary=True)
    if stop in {"guardrail_intervened", "content_filtered", "max_tokens"}:
        reply = await _reply(converse, stream, _MESSAGES)
        expected = "length" if stop == "max_tokens" else "content_filter"
        assert reply.choices[0].finish_reason == expected
    else:
        with pytest.raises(exceptions.ProviderError, match=stop):
            await _reply(converse, stream, _MESSAGES)


@pytest.mark.parametrize("partial", [False, True])
async def test_converse_missing_stop(monkeypatch, converse, partial):
    result = (
        sdk._frame(
            "contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "partial"}}
        )
        if partial
        else b""
    )
    sent = sdk._stub(monkeypatch, result, binary=True)
    with pytest.raises(exceptions.ProviderError, match="finish"):
        async for _ in converse.stream(_MESSAGES):
            pass
    assert len(sent) == 1


@pytest.mark.parametrize("stream", [False, True])
async def test_signed_converse_tool_replay(monkeypatch, converse, stream):
    signed = {"reasoningText": {"text": "abc", "signature": "keep-me"}}
    redacted = {"redactedContent": "AQID"}
    if stream:
        result = b"".join(
            sdk._frame(
                "contentBlockDelta",
                {"contentBlockIndex": index, "delta": {"reasoningContent": part}},
            )
            for index, part in [
                (0, {"text": "a"}),
                (0, {"text": "bc"}),
                (0, {"signature": "keep-me"}),
                (1, redacted),
            ]
        )
        result += _converse_tool(2, '{"color":"blue"}')
    else:
        result = sdk._tool_reply("bedrock", sdk._CLAUDE, False)
        assert isinstance(result, dict)
        result["output"]["message"]["content"][:0] = [
            {"reasoningContent": signed},
            {"reasoningContent": redacted},
        ]
    sdk._stub(monkeypatch, result, binary=True)
    params = GenerationParams(tools=[sdk.lookup])
    reply = await _reply(converse, stream, _MESSAGES, params)
    message = reply.choices[0].message
    assert not message.content
    sent = sdk._stub(monkeypatch, sdk._result("bedrock", sdk._CLAUDE, False))
    await converse.complete(
        [
            *_MESSAGES,
            json.loads(message.model_dump_json(exclude_none=True)),
            sdk._messages()[-1],
        ],
        params,
    )
    assistant = sent[0][2]["messages"][-2]
    first, second, third = assistant["content"]
    assert first == {"reasoningContent": signed}
    assert second == {"reasoningContent": redacted}
    assert third["toolUse"]["toolUseId"] == "call_a"


@pytest.mark.parametrize("provider, model", _CLAUDE_ROUTES)
async def test_claude_tool_image(monkeypatch, provider, model):
    sent = sdk._stub(monkeypatch, sdk._result(provider, model, False))
    gen = LLMGenerator(model=f"{provider}/{model}", retry_policy=None)
    messages = sdk._messages()
    messages[-1]["content"] = [
        {"type": "text", "text": "navy"},
        messages[1]["content"][1],
    ]
    await gen.complete(messages, GenerationParams(tools=[sdk.lookup]))
    user, _, result = sent[0][2]["messages"]
    block = result["content"][0]
    assert block["tool_use_id"] == "call_a"
    text, image = block["content"]
    assert text["text"] == "navy"
    assert image == user["content"][1]
    assert image["type"] == "image"
    assert image["source"]["data"] == sdk._PNG


@tool
def ping() -> str:
    """Return a short acknowledgement."""
    return "ok"


def _converse_tool(index: int, arguments: str | None = None):
    spec = {"toolUseId": "call_a", "name": "ping" if arguments is None else "lookup"}
    data = sdk._frame(
        "contentBlockStart", {"contentBlockIndex": index, "start": {"toolUse": spec}}
    )
    if arguments is not None:
        data += sdk._frame(
            "contentBlockDelta",
            {"contentBlockIndex": index, "delta": {"toolUse": {"input": arguments}}},
        )
    return (
        data
        + sdk._frame("contentBlockStop", {"contentBlockIndex": index})
        + sdk._frame("messageStop", {"stopReason": "tool_use"})
    )


@pytest.mark.parametrize("provider, model", [("bedrock", sdk._CLAUDE), *_CLAUDE_ROUTES])
async def test_empty_tool_input(monkeypatch, provider, model):
    if provider == "bedrock":
        result = _converse_tool(0)
    else:
        message = sdk._result(provider, model, False)
        assert isinstance(message, dict)
        message.update(content=[], stop_reason=None)
        result = sdk._events(
            [
                {"type": "message_start", "message": message},
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {
                        "type": "tool_use",
                        "name": "ping",
                        "id": "call_a",
                        "input": {},
                    },
                },
                {"type": "content_block_stop", "index": 0},
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                    "usage": {"output_tokens": 5},
                },
                {"type": "message_stop"},
            ],
            invoke=provider == "bedrock_invoke",
        )
    sdk._stub(monkeypatch, result, binary=provider in {"bedrock", "bedrock_invoke"})
    gen = LLMGenerator(model=f"{provider}/{model}", retry_policy=None)
    reply = await _reply(gen, True, _MESSAGES, GenerationParams(tools=[ping]))
    (call,) = reply.choices[0].message.tool_calls
    assert call.function.name == "ping"
    assert json.loads(call.function.arguments) == {}


@pytest.mark.parametrize("arguments", ['{"color":', "[]"])
async def test_invalid_tool_input_is_not_empty(monkeypatch, converse, arguments):
    sdk._stub(monkeypatch, _converse_tool(0, arguments), binary=True)
    with pytest.raises(exceptions.ProviderError, match="tool arguments"):
        await _reply(converse, True, _MESSAGES, GenerationParams(tools=[sdk.lookup]))
