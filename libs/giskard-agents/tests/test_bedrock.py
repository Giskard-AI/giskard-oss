"""Run the real Bedrock SDKs against offline AWS event and HTTP fixtures."""

import base64
import json
import os
import struct
import zlib
from pathlib import Path
from runpy import run_path
from typing import Any
from unittest.mock import Mock, patch
from urllib.parse import unquote

import httpx
import pytest
from giskard.agents import GenerationParams, tool

pytest.importorskip("any_llm")
pytest.importorskip("boto3")
httpx2 = pytest.importorskip("httpx2")
awsrequest = pytest.importorskip("botocore.awsrequest")
httpsession = pytest.importorskip("botocore.httpsession")

from giskard.agents import LLMGenerator  # noqa: E402

pytestmark = pytest.mark.any_llm
_RUNTIME = "https://bedrock-runtime.us-east-1.amazonaws.com"
_MANTLE = "https://bedrock-mantle.us-east-1.api.aws"
_CLAUDE = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
_GPT = "openai.gpt-oss-20b"
_SMOKE = Path(__file__).parent / "functional" / "bedrock_smoke.py"
_ROUTES = [
    ("bedrock", "us.amazon.nova-lite-v1:0", "/model/{model}/converse"),
    ("bedrock_invoke", _CLAUDE, "/model/{model}/invoke"),
    ("bedrock_messages", _CLAUDE, "/anthropic/v1/messages"),
    ("bedrock_chat", _GPT + "-1:0", "/openai/v1/chat/completions"),
    ("bedrock_responses", "us.openai.gpt-5.4", "/openai/v1/responses"),
    ("bedrock_mantle", _GPT, "/v1/chat/completions"),
    ("bedrock_mantle_responses", _GPT, "/v1/responses"),
    ("bedrock_mantle_messages", "anthropic.claude-haiku-4-5", "/anthropic/v1/messages"),
    ("bedrock_mantle", "openai.gpt-5.4", "/openai/v1/chat/completions"),
    ("bedrock_mantle_responses", "openai.gpt-5.4", "/openai/v1/responses"),
    ("bedrock_mantle", "openai.gpt-6.2-astra", "/openai/v1/chat/completions"),
    ("bedrock_mantle_responses", "openai.gpt-6.2-astra", "/openai/v1/responses"),
    ("bedrock_mantle", "openai.gpt-daybreak-blue-6-sol", "/openai/v1/chat/completions"),
    ("bedrock_mantle_responses", "openai.gpt-oss-safeguard-20b", "/v1/responses"),
]

# 48 x 48 solid blue PNG.
_PNG = (Path(__file__).parent / "data" / "bedrock-blue.png.b64").read_text().strip()


@pytest.fixture(params=["iam", "bearer"])
def bedrock_auth(monkeypatch, request):
    pytest.importorskip("boto3")
    monkeypatch.setenv("AWS_CONFIG_FILE", os.devnull)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", os.devnull)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.delenv("AWS_DEFAULT_PROFILE", raising=False)
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.delenv("AWS_BEDROCK_BASE_URL", raising=False)
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "test-session")
    if request.param == "iam":
        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    else:
        monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "test-token")
    return request.param


@tool
def lookup(color: str) -> str:
    """Look up a color."""
    return color


def _messages() -> list[Any]:
    return [
        {"role": "system", "content": "Answer briefly."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Name this color."},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{_PNG}"},
                },
            ],
        },
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_a",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"color":"blue"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_a", "content": "navy"},
    ]


def _frame(kind, data):
    """One AWS binary event with string headers and both CRCs."""
    headers = b""
    for key, value in [
        (b":message-type", b"event"),
        (b":event-type", kind.encode()),
        (b":content-type", b"application/json"),
    ]:
        headers += bytes([len(key)]) + key + struct.pack(">BH", 7, len(value)) + value
    body = json.dumps(data).encode()
    prelude = struct.pack(">II", 16 + len(headers) + len(body), len(headers))
    message = prelude + struct.pack(">I", zlib.crc32(prelude)) + headers + body
    return message + struct.pack(">I", zlib.crc32(message))


def _events(events, *, invoke=False):
    if invoke:
        return b"".join(
            _frame(
                "chunk",
                {"bytes": base64.b64encode(json.dumps(event).encode()).decode()},
            )
            for event in events
        )
    return b"".join(
        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()
        for event in events
    )


def _result(provider, model, stream) -> dict[str, Any] | bytes:
    """Supply enough provider-native data to exercise each SDK's decoder."""
    if provider == "bedrock":
        if stream:
            return _frame(
                "contentBlockDelta", {"delta": {"text": "OK"}, "contentBlockIndex": 0}
            ) + _frame("messageStop", {"stopReason": "end_turn"})
        return {
            "output": {"message": {"role": "assistant", "content": [{"text": "OK"}]}},
            "stopReason": "end_turn",
        }
    if provider.endswith(("_messages", "_invoke")):
        message = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 4, "output_tokens": 1},
        }
        if stream:
            return _events(
                [
                    {"type": "message_start", "message": message},
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "text", "text": ""},
                    },
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": "OK"},
                    },
                    {"type": "content_block_stop", "index": 0},
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                        "usage": {"output_tokens": 1},
                    },
                    {"type": "message_stop"},
                ],
                invoke=provider == "bedrock_invoke",
            )
        return {
            **message,
            "content": [{"type": "text", "text": "OK"}],
            "stop_reason": "end_turn",
        }
    if provider.endswith("_responses"):
        response = {
            "id": "resp_1",
            "created_at": 1,
            "model": model,
            "object": "response",
            "status": "completed",
            "error": None,
            "usage": {"input_tokens": 4, "output_tokens": 1, "total_tokens": 5},
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "OK"}],
                }
            ],
        }
        if stream:
            return _events(
                [
                    {"type": "response.created", "response": response},
                    {"type": "response.output_text.delta", "delta": "OK"},
                    {"type": "response.completed", "response": response},
                ]
            )
        return response
    base = {"id": "cc_1", "created": 1, "model": model}
    parts = (
        ["<rea", "soning>hidden", "</reason", "ing>\n", "OK"]
        if model.startswith(_GPT)
        else ["OK"]
    )
    if stream:
        events = [
            {
                **base,
                "object": "chat.completion.chunk",
                "choices": [
                    {"index": 0, "delta": {"content": part}, "finish_reason": None}
                ],
            }
            for part in parts
        ]
        events.append(
            {
                **base,
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
        )
        return (
            b"".join(f"data: {json.dumps(event)}\n\n".encode() for event in events)
            + b"data: [DONE]\n\n"
        )
    return {
        **base,
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "".join(parts)},
                "finish_reason": "stop",
            }
        ],
    }


def _stub(monkeypatch, result, *, binary=False):
    sent = []
    mime = "application/json"
    if isinstance(result, bytes):
        mime = "application/vnd.amazon.eventstream" if binary else "text/event-stream"
    else:
        result = json.dumps(result).encode()

    def boto_send(_session, request):
        sent.append(
            (
                request.url,
                httpx.Headers(request.headers),
                json.loads(request.body or b"{}"),
            )
        )
        raw = Mock()
        if request.method == "GET":
            raw.stream.return_value = [
                b'{"models":[{"modelArn":"arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-lite-v1:0"}]}'
            ]
        else:
            raw.stream.return_value = [result]
        return awsrequest.AWSResponse(request.url, 200, {"content-type": mime}, raw)

    async def send(_transport, request):
        sent.append((str(request.url), request.headers, json.loads(request.content)))
        module = httpx if isinstance(request, httpx.Request) else httpx2
        return module.Response(200, headers={"content-type": mime}, content=result)

    monkeypatch.setattr(httpsession.URLLib3Session, "send", boto_send)
    for module in (httpx, httpx2):
        monkeypatch.setattr(module.AsyncHTTPTransport, "handle_async_request", send)
    return sent


def _tool_reply(provider, model, stream):
    """Encode the same function call on the four different wire protocols."""
    args = {"color": "blue"}
    encoded = json.dumps(args)
    response = _result(provider, model, False)
    assert isinstance(response, dict)
    if provider == "bedrock":
        spec = {"toolUseId": "call_a", "name": "lookup"}
        if stream:
            return (
                _frame(
                    "contentBlockStart",
                    {"contentBlockIndex": 0, "start": {"toolUse": spec}},
                )
                + _frame(
                    "contentBlockDelta",
                    {"contentBlockIndex": 0, "delta": {"toolUse": {"input": encoded}}},
                )
                + _frame("messageStop", {"stopReason": "tool_use"})
            )
        response["output"]["message"]["content"] = [
            {"toolUse": {**spec, "input": args}}
        ]
        response["stopReason"] = "tool_use"
    elif provider.endswith(("_messages", "_invoke")):
        block = {"id": "call_a", "type": "tool_use", "name": "lookup"}
        if stream:
            return _events(
                [
                    {
                        "type": "message_start",
                        "message": {**response, "content": [], "stop_reason": None},
                    },
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {**block, "input": {}},
                    },
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "input_json_delta", "partial_json": encoded},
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
        response["content"] = [{**block, "input": args}]
        response["stop_reason"] = "tool_use"
    elif provider.endswith("_responses"):
        item = {
            "type": "function_call",
            "name": "lookup",
            "call_id": "call_a",
            "arguments": encoded,
        }
        response["output"] = [item]
        if stream:
            return _events(
                [
                    {
                        "type": "response.created",
                        "response": {**response, "output": []},
                    },
                    # The first two output items may contain reasoning or text.
                    {
                        "type": "response.output_item.added",
                        "output_index": 2,
                        "item": {**item, "arguments": ""},
                    },
                    {
                        "type": "response.function_call_arguments.delta",
                        "output_index": 2,
                        "delta": encoded[:5],
                    },
                    {
                        "type": "response.function_call_arguments.delta",
                        "output_index": 2,
                        "delta": encoded[5:],
                    },
                    {"type": "response.completed", "response": response},
                ]
            )
    else:
        call = {
            "id": "call_a",
            "type": "function",
            "function": {"name": "lookup", "arguments": encoded},
        }
        response["choices"][0]["finish_reason"] = "tool_calls"
        if stream:
            response["object"] = "chat.completion.chunk"
            response["choices"][0].pop("message")
            response["choices"][0]["delta"] = {"tool_calls": [{"index": 0, **call}]}
            return f"data: {json.dumps(response)}\n\ndata: [DONE]\n\n".encode()
        response["choices"][0]["message"] = {"role": "assistant", "tool_calls": [call]}
    return response


@pytest.mark.parametrize(
    "provider,model", [(provider, model) for provider, model, _ in _ROUTES[:8]]
)
@pytest.mark.parametrize("stream", [False, True])
async def test_bedrock_tool_reply(monkeypatch, provider, model, stream):
    accumulator = pytest.importorskip("any_llm.utils.streaming")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "test-token")
    monkeypatch.delenv("AWS_BEDROCK_BASE_URL", raising=False)
    _stub(
        monkeypatch,
        _tool_reply(provider, model, stream),
        binary=provider in {"bedrock", "bedrock_invoke"},
    )
    gen = LLMGenerator(model=f"{provider}/{model}", retry_policy=None)
    params = GenerationParams(max_tokens=32, tools=[lookup])
    if stream:
        reply = await accumulator.aaccumulate_chunks(
            gen.stream(_messages()[:2], params)
        )
    else:
        reply = await gen.complete(_messages()[:2], params)
    assert reply.choices[0].finish_reason == "tool_calls"
    calls = reply.choices[0].message.tool_calls
    assert calls
    (call,) = calls
    assert call.type == "function"
    assert call.id == "call_a"
    assert call.function.name == "lookup"
    assert json.loads(call.function.arguments) == {"color": "blue"}


@pytest.mark.parametrize("provider,model,path", _ROUTES)
@pytest.mark.parametrize("stream", [False, True])
async def test_bedrock_request(
    monkeypatch, bedrock_auth, provider, model, path, stream
):
    mantle = provider.startswith("bedrock_mantle")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unrelated.example/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-key")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "unrelated-project")
    monkeypatch.setenv("OPENAI_ORG_ID", "unrelated-org")
    monkeypatch.setenv("AWS_ENDPOINT_URL_BEDROCK_RUNTIME", "https://unrelated.example")
    binary = provider in {"bedrock", "bedrock_invoke"}
    sent = _stub(monkeypatch, _result(provider, model, stream), binary=binary)
    gen = LLMGenerator(model=f"{provider}/{model}", retry_policy=None)
    params = GenerationParams(max_tokens=64, tools=[lookup])
    metadata = {"api_base": "https://untrusted.example"}
    if stream:
        text = "".join(
            [
                choice.delta.content or ""
                async for chunk in gen.stream(_messages(), params, metadata)
                for choice in chunk.choices
            ]
        )
    else:
        reply = await gen.complete(_messages(), params, metadata)
        text = reply.choices[0].message.content
    assert text == "OK"
    ((url, headers, body),) = sent
    assert "openai-project" not in headers
    assert "openai-organization" not in headers
    if stream and binary:
        path += "-stream" if provider == "bedrock" else "-with-response-stream"
    assert unquote(url) == (_MANTLE if mantle else _RUNTIME) + path.format(model=model)
    if bedrock_auth == "iam":
        auth = headers["authorization"]
        service = "bedrock-mantle" if mantle else "bedrock"
        assert auth.startswith("AWS4-HMAC-SHA256 ")
        assert f"/us-east-1/{service}/aws4_request" in auth
        assert headers["x-amz-security-token"] == "test-session"
        assert "x-api-key" not in headers
    elif provider.endswith("_messages"):
        assert headers["x-api-key"] == "test-token"
        assert "authorization" not in headers
    else:
        assert headers["authorization"] == "Bearer test-token"
    assert "test-token" not in gen.model_dump_json()
    if not binary:
        assert body["model"] == model
        assert body.get("stream", False) == stream
    wire = json.dumps(body)
    assert _PNG in wire and "lookup" in wire and "call_a" in wire and "navy" in wire
    if provider == "bedrock":
        assert body["inferenceConfig"]["maxTokens"] == 64
        assert body["toolConfig"]["tools"][0]["toolSpec"]["name"] == "lookup"
        assert body["messages"][0]["content"][1]["image"]["format"] == "png"
    elif provider.endswith(("_invoke", "_messages")):
        assert body["max_tokens"] == 64
        assert body["tools"][0]["name"] == "lookup"
        assert body["messages"][0]["content"][1]["source"]["media_type"] == "image/png"
        if provider == "bedrock_invoke":
            assert body["anthropic_version"] == "bedrock-2023-05-31"
        else:
            assert headers["anthropic-version"] == "2023-06-01"
    elif provider.endswith("_responses"):
        assert body["store"] is False
        assert body["max_output_tokens"] == 64
        assert body["tools"][0]["name"] == "lookup"
        assert body["input"][1]["content"][1]["type"] == "input_image"
        assert body["input"][-1]["type"] == "function_call_output"
    else:
        assert body["max_completion_tokens"] == 64
        assert "max_tokens" not in body
        assert body["tools"][0]["function"]["name"] == "lookup"
        assert body["messages"][1]["content"][1]["type"] == "image_url"


@pytest.mark.parametrize("provider", ["bedrock_mantle", "bedrock_mantle_responses"])
async def test_explicit_mantle_openai_path(monkeypatch, provider):
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "test-token")
    monkeypatch.setenv("AWS_BEDROCK_BASE_URL", f"{_MANTLE}/openai/v1/")
    sent = _stub(monkeypatch, _result(provider, "model", False))
    gen = LLMGenerator(model=f"{provider}/model", retry_policy=None)
    await gen.complete(_messages()[:2])
    path = "responses" if provider.endswith("responses") else "chat/completions"
    assert sent[0][0] == f"{_MANTLE}/openai/v1/{path}"


@pytest.mark.parametrize("provider", ["bedrock_mantle", "bedrock_mantle_responses"])
@pytest.mark.parametrize("base", ["v1", "openai/v1"])
async def test_mantle_reselects_path_on_model_change(monkeypatch, provider, base):
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "test-token")
    monkeypatch.setenv("AWS_BEDROCK_BASE_URL", f"{_MANTLE}/{base}")
    sent = _stub(monkeypatch, _result(provider, _GPT, False))
    gen = LLMGenerator(model=f"{provider}/{_GPT}", retry_policy=None)
    await gen.complete(_messages()[:2])
    gen.model = f"{provider}/openai.gpt-5.4"
    await gen.complete(_messages()[:2])
    gen.model = f"{provider}/{_GPT}"
    await gen.complete(_messages()[:2])
    path = "responses" if provider.endswith("responses") else "chat/completions"
    assert [url for url, _, _ in sent] == [
        f"{_MANTLE}/v1/{path}",
        f"{_MANTLE}/openai/v1/{path}",
        f"{_MANTLE}/v1/{path}",
    ]


async def test_runtime_responses_rejects_gpt_oss_before_dispatch(
    monkeypatch, bedrock_auth
):
    sent = _stub(monkeypatch, {})
    invalid = f"bedrock_responses/{_GPT}-1:0"
    with pytest.raises(ValueError, match="GPT-OSS"):
        LLMGenerator(model=invalid)
    gen = LLMGenerator(model="bedrock_responses/us.openai.gpt-5.4", retry_policy=None)
    gen.model = invalid
    with pytest.raises(ValueError, match="GPT-OSS"):
        await anext(gen.stream(_messages()[:2]))
    assert sent == []


async def test_bedrock_preserves_inference_profile_arn(monkeypatch, bedrock_auth):
    arn = (
        "arn:aws:bedrock:us-east-1:123456789012:"
        "inference-profile/us.amazon.nova-lite-v1:0"
    )
    sent = _stub(monkeypatch, _result("bedrock", arn, False))
    gen = LLMGenerator(model=f"bedrock/{arn}")
    restored = LLMGenerator.model_validate_json(gen.model_dump_json())
    reply = await restored.complete(_messages()[:2])
    assert reply.choices[0].message.content == "OK"
    ((url, _, _),) = sent
    assert unquote(url) == f"{_RUNTIME}/model/{arn}/converse"


async def test_converse_profile_lookup_stays_regional(monkeypatch, bedrock_auth):
    model = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123def456"
    monkeypatch.setenv("AWS_ENDPOINT_URL", "https://unrelated.example")
    monkeypatch.setenv("AWS_ENDPOINT_URL_BEDROCK", "https://unrelated.example")
    if bedrock_auth == "bearer":
        monkeypatch.setenv("AWS_PROFILE", "missing")
        monkeypatch.setenv("AWS_DEFAULT_PROFILE", "missing")
    sent = _stub(monkeypatch, _result("bedrock", model, False))
    gen = LLMGenerator(model=f"bedrock/{model}", retry_policy=None)
    reply = await gen.complete(_messages()[:2], GenerationParams(timeout=10))
    assert reply.choices[0].message.content == "OK"
    assert [unquote(url) for url, _, _ in sent] == [
        f"https://bedrock.us-east-1.amazonaws.com/inference-profiles/{model}",
        f"{_RUNTIME}/model/{model}/converse",
    ]
    for _, headers, _ in sent:
        if bedrock_auth == "bearer":
            assert headers["authorization"] == "Bearer test-token"
        else:
            assert headers["authorization"].startswith("AWS4-HMAC-SHA256 ")


@pytest.mark.parametrize("provider", ["bedrock_chat", "bedrock_mantle"])
async def test_chat_requires_a_model_stop(monkeypatch, bedrock_auth, provider):
    errors = pytest.importorskip("any_llm.exceptions")
    _stub(monkeypatch, b"data: [DONE]\n\n")
    model = _GPT + ("-1:0" if provider == "bedrock_chat" else "")
    gen = LLMGenerator(model=f"{provider}/{model}", retry_policy=None)
    with pytest.raises(errors.ProviderError, match="model stop"):
        async for _ in gen.stream(_messages()[:2]):
            pytest.fail("Expected an empty, incomplete stream")


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("provider", ["bedrock", "bedrock_chat", "bedrock_mantle"])
async def test_reasoning_wrappers_on_tool_continuation(
    monkeypatch, bedrock_auth, provider, stream
):
    nova = provider == "bedrock"
    model = "us.amazon.nova-lite-v1:0" if nova else _GPT
    if provider == "bedrock_chat":
        model += "-1:0"
    tag = "thinking" if nova else "reasoning"
    answer = f"OK <{tag}>literal</{tag}>"
    text = f" <{tag}>first</{tag}>\n<{tag}>second</{tag}> {answer}"
    data = _result(provider, model, False)
    assert isinstance(data, dict)
    if stream and nova:
        data = b"".join(
            _frame(
                "contentBlockDelta", {"delta": {"text": char}, "contentBlockIndex": 0}
            )
            for char in text
        ) + _frame("messageStop", {"stopReason": "end_turn"})
    elif stream:
        chunks: list[dict[str, Any]] = [
            {
                "id": "c",
                "created": 1,
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [
                    {"index": 0, "delta": {"content": char}, "finish_reason": None}
                ],
            }
            for char in text
        ]
        chunks[-1]["choices"][0]["finish_reason"] = "stop"
        data = (
            b"".join(f"data: {json.dumps(chunk)}\n\n".encode() for chunk in chunks)
            + b"data: [DONE]\n\n"
        )
    elif nova:
        data["output"]["message"]["content"] = [{"text": text}]
    else:
        data["choices"][0]["message"]["content"] = text
    _stub(monkeypatch, data, binary=nova)
    gen = LLMGenerator(model=f"{provider}/{model}", retry_policy=None)
    if stream:
        visible = "".join(
            [
                c.delta.content or ""
                async for chunk in gen.stream(_messages())
                for c in chunk.choices
            ]
        )
    else:
        visible = (await gen.complete(_messages())).choices[0].message.content
    assert visible == answer


@pytest.mark.parametrize(
    "variable, value",
    [
        ("AWS_REGION", "invalid.example/path"),
        ("AWS_BEDROCK_BASE_URL", "https://untrusted.example/v1"),
    ],
)
async def test_bedrock_mantle_rejects_non_aws_routes(monkeypatch, variable, value):
    from giskard.agents import LLMGenerator

    pytest.importorskip("boto3")
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "test-token")
    monkeypatch.setenv(variable, value)
    generator = LLMGenerator(model="bedrock_mantle/openai.gpt-oss-20b")
    with pytest.raises(ValueError, match=variable):
        generator._client()


async def test_cut_off_responses_stream_does_not_replay_partial_text(monkeypatch):
    errors = pytest.importorskip("any_llm.exceptions")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "test-token")
    sent = _stub(
        monkeypatch,
        _events([{"type": "response.output_text.delta", "delta": "partial"}]),
    )
    generator = LLMGenerator(model="bedrock_responses/us.openai.gpt-5.4")
    chunks = generator.stream(_messages()[:2])
    first = await anext(chunks)
    assert first.choices[0].delta.content == "partial"
    with pytest.raises(errors.ProviderError, match="ended early"):
        await anext(chunks)
    assert len(sent) == 1


@pytest.mark.parametrize("auth", ["key", "iam"])
def test_smoke_credentials_are_isolated(tmp_path, auth):
    configure = run_path(str(_SMOKE))["_configure"]
    files = {
        "AWS_CONFIG_FILE": str(tmp_path / "profile-config"),
        "AWS_SHARED_CREDENTIALS_FILE": str(tmp_path / "profile-credentials"),
    }
    env = {**files, "AWS_PROFILE": "sample", "AWS_BEARER_TOKEN_BEDROCK": "test-token"}
    home = str(tmp_path / "isolated")
    with patch.dict(os.environ, env, clear=True), patch("logging.disable"):
        configure(auth, home)
        assert os.environ["HOME"] == home
        assert ("AWS_BEARER_TOKEN_BEDROCK" in os.environ) == (auth == "key")
        assert ("AWS_PROFILE" in os.environ) == (auth == "iam")
        for name, path in files.items():
            assert os.environ[name] == (path if auth == "iam" else os.devnull)


@pytest.mark.parametrize(
    "original, replacement, expected",
    [
        (b"blue", b"blue", "PASS"),
        (b"blue", b"red", "wrong-tool"),
        (b"lookup", b"other", "wrong-tool"),
    ],
)
async def test_smoke_checks_streamed_tool_name_and_arguments(
    monkeypatch, original, replacement, expected
):
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "test-token")
    monkeypatch.delenv("AWS_BEDROCK_BASE_URL", raising=False)
    provider = "bedrock_mantle_responses"
    response = _tool_reply(provider, _GPT, True)
    assert isinstance(response, bytes)
    _stub(monkeypatch, response.replace(original, replacement))
    check = run_path(str(_SMOKE))["_check"]
    assert await check(provider, _GPT, True, "tool") == expected
