"""Native Bedrock clients behind the any-llm chat interface."""

import asyncio
import os
import re
from abc import ABC
from collections.abc import AsyncIterator, Callable
from typing import Any, override

import boto3
import botocore.session
import httpx
import httpx2
from anthropic import AsyncAnthropic, AsyncAnthropicBedrock, AsyncAnthropicBedrockMantle
from any_llm import AnyLLM
from any_llm.exceptions import ProviderError
from any_llm.providers.anthropic import BaseAnthropicProvider
from any_llm.providers.bedrock import BedrockProvider
from any_llm.providers.openai import BaseOpenAIProvider
from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionChunk,
    CompletionParams,
)
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.config import Config
from botocore.exceptions import NoCredentialsError
from openai import AsyncOpenAI
from openai.providers import bedrock

from .bedrock_native import ClaudeMixin, ConverseProvider
from .bedrock_responses import responses_completion


class _RuntimeSigner:
    """Sign the final SDK request for Runtime's OpenAI and Messages APIs."""

    def __init__(self, region: str):
        self.region = region
        self.session = boto3.Session(region_name=region)

    async def __call__(self, request: httpx.Request | httpx2.Request) -> None:
        if request.url.host != f"bedrock-runtime.{self.region}.amazonaws.com":
            raise ValueError("Refusing to sign a request outside Bedrock Runtime")
        # These SDKs normally send their own API keys. IAM replaces them.
        request.headers.pop("authorization", None)
        request.headers.pop("x-api-key", None)
        aws = AWSRequest(
            method=request.method,
            url=str(request.url),
            data=request.content,
            headers={"Content-Type": request.headers["content-type"]},
        )
        await asyncio.to_thread(self._sign, aws)
        request.headers.update(dict(aws.headers.items()))

    def _sign(self, request: AWSRequest) -> None:
        credentials = self.session.get_credentials()
        if credentials is None:
            raise NoCredentialsError()
        SigV4Auth(
            credentials.get_frozen_credentials(), "bedrock", self.region
        ).add_auth(request)


def _mantle_url(region: str, model: str) -> str:
    host = f"https://bedrock-mantle.{region}.api.aws"
    url = (os.getenv("AWS_BEDROCK_BASE_URL") or f"{host}/v1").rstrip("/")
    if url not in {f"{host}/v1", f"{host}/openai/v1"}:
        raise ValueError(f"AWS_BEDROCK_BASE_URL must be {host}/v1 or {host}/openai/v1")
    # Hosted GPT models (including Daybreak) and GPT OSS have different paths.
    if model.startswith("openai.gpt-oss-"):
        return f"{host}/v1"
    if model.startswith("openai.gpt-"):
        return f"{host}/openai/v1"
    return url


class _MessagesClient(AsyncAnthropic):
    """Bedrock's Messages API uses x-api-key for a Bedrock bearer token."""

    @property
    @override
    def auth_headers(self) -> dict[str, str]:
        return {"x-api-key": self.api_key} if self.api_key else {}


def create_bedrock_client(provider: str, model: str) -> AnyLLM:
    """Select an AWS SDK client without taking credentials or URLs from a scenario."""
    region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION")
    if not region:
        region = boto3.Session().region_name
    if not region or not re.fullmatch(r"[a-z0-9-]+", region):
        raise ValueError("Set a valid AWS_REGION or AWS_DEFAULT_REGION for Bedrock")

    runtime = f"https://bedrock-runtime.{region}.amazonaws.com"
    token = os.getenv(BedrockProvider.ENV_API_KEY_NAME) or None
    if provider == "bedrock":
        # Use a session-local profile source in key mode. A missing ambient
        # AWS_PROFILE must not trigger IAM resolution or affect other clients.
        session = (
            botocore.session.Session(session_vars={"profile": (None, None, None, None)})
            if token
            else None
        )
        return _Converse(
            botocore_session=session,
            unified_exceptions=True,
            region_name=region,
            api_base=runtime,
            # any-llm also creates a control client for GetInferenceProfile.
            config=Config(
                retries={"total_max_attempts": 1}, ignore_configured_endpoint_urls=True
            ),
        )

    # The Anthropic and OpenAI SDKs natively sign Mantle and InvokeModel.
    # For Runtime's compatible endpoints sign the serialized body in HTTPX.
    hooks: dict[str, list[Callable[..., Any]]] = {}
    if not token and provider in {
        "bedrock_chat",
        "bedrock_responses",
        "bedrock_messages",
    }:
        hooks["request"] = [_RuntimeSigner(region)]
    claude: Any
    if provider == "bedrock_invoke":
        claude = AsyncAnthropicBedrock(
            aws_region=region,
            api_key=token,
            base_url=runtime,
            max_retries=0,
            open_telemetry=False,
        )
        return _Invoke(client=claude, unified_exceptions=True)
    if provider == "bedrock_mantle_messages" and not token:
        claude = AsyncAnthropicBedrockMantle(
            aws_region=region,
            base_url=f"https://bedrock-mantle.{region}.api.aws/anthropic",
            default_headers={"anthropic-version": "2023-06-01"},
            max_retries=0,
            open_telemetry=False,
        )
    elif provider.endswith("_messages"):
        host = (
            runtime
            if provider == "bedrock_messages"
            else f"https://bedrock-mantle.{region}.api.aws"
        )
        claude = _MessagesClient(
            api_key=token or "sigv4",
            base_url=f"{host}/anthropic",
            default_headers={"anthropic-version": "2023-06-01"},
            http_client=httpx2.AsyncClient(event_hooks=hooks),
            max_retries=0,
            open_telemetry=False,
        )
    else:
        if provider.startswith("bedrock_mantle"):
            client = AsyncOpenAI(
                provider=bedrock(
                    region=region, api_key=token, base_url=_mantle_url(region, model)
                ),
                max_retries=0,
            )
        else:
            client = AsyncOpenAI(
                api_key=token or "sigv4",
                base_url=f"{runtime}/openai/v1",
                http_client=httpx.AsyncClient(event_hooks=hooks),
                max_retries=0,
            )
            # The SDK reads OPENAI_PROJECT_ID and OPENAI_ORG_ID when these
            # are omitted. Runtime interprets OpenAI-Project as an AWS project.
            client.project = client.organization = None
        adapter = _Responses if provider.endswith("_responses") else _Chat
        return adapter(client=client, unified_exceptions=True)
    return _Claude(client=claude, unified_exceptions=True)


class _BoundClient(AnyLLM, ABC):
    """Reuse any-llm's converters with an already authenticated SDK client."""

    PROVIDER_NAME = "bedrock"
    PROVIDER_DOCUMENTATION_URL = BedrockProvider.PROVIDER_DOCUMENTATION_URL
    ENV_API_KEY_NAME = BedrockProvider.ENV_API_KEY_NAME

    @override
    def _verify_and_set_api_key(self, api_key: str | None = None) -> str | None:
        return api_key

    @override
    def _init_client(
        self, api_key: str | None = None, api_base: str | None = None, **kwargs: Any
    ) -> None:
        self.client = kwargs["client"]


class _Claude(_BoundClient, ClaudeMixin):
    """Translate chat messages, tools and images for Claude on AWS."""


class _Invoke(_Claude):
    @staticmethod
    @override
    def _convert_completion_params(
        params: CompletionParams, **kwargs: Any
    ) -> dict[str, Any]:
        options = BaseAnthropicProvider._convert_completion_params(params, **kwargs)
        # InvokeModel requires the Bedrock-specific version in the request body.
        options.setdefault("extra_body", {})["anthropic_version"] = "bedrock-2023-05-31"
        return options


class _Responses(_BoundClient, BaseOpenAIProvider):
    @override
    async def _acompletion(
        self, params: CompletionParams, **kwargs: Any
    ) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
        return await responses_completion(self.client, params, **kwargs)


class _Converse(ConverseProvider):
    @override
    async def _acompletion(
        self, params: CompletionParams, **kwargs: Any
    ) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
        reply = await super()._acompletion(params, **kwargs)
        if "amazon.nova-" in params.model_id:
            return _visible_answer(reply, "thinking")
        return reply


class _Chat(_BoundClient, BaseOpenAIProvider):
    @override
    async def _acompletion(
        self, params: CompletionParams, **kwargs: Any
    ) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
        reply = await super()._acompletion(params, **kwargs)
        tag = "reasoning" if params.model_id.startswith("openai.gpt-oss-") else None
        return _visible_answer(reply, tag)


def _visible_answer(
    reply: ChatCompletion | AsyncIterator[ChatCompletionChunk], tag: str | None
) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
    if not isinstance(reply, ChatCompletion):
        return _answer_chunks(reply, tag)
    if tag:
        for choice in reply.choices:
            if choice.message.content:
                choice.message.content = _ReasoningPrefix(tag).feed(
                    choice.message.content, final=True
                )
    return reply


class _ReasoningPrefix:
    """Consume consecutive leading blocks without buffering private text."""

    def __init__(self, tag: str):
        self.start = f"<{tag}>"
        self.end = f"</{tag}>"
        self.inside = False
        self.stripped = False
        self.pending = ""
        self.done = False

    def feed(self, text: str, *, final: bool = False) -> str:
        if self.done:
            return text
        self.pending += text
        while True:
            if self.inside:
                _, end, answer = self.pending.partition(self.end)
                if not end:
                    # Only a split closing tag can matter in the next chunk.
                    self.pending = self.pending[1 - len(self.end) :]
                    return ""
                self.inside = False
                self.stripped = True
                self.pending = answer
            candidate = self.pending.lstrip()
            if candidate.startswith(self.start):
                self.inside = True
                self.pending = candidate[len(self.start) :]
                continue
            if not final and self.start.startswith(candidate):
                return ""
            self.done = True
            return candidate if self.stripped else self.pending


async def _answer_chunks(
    chunks: AsyncIterator[ChatCompletionChunk],
    tag: str | None,
) -> AsyncIterator[ChatCompletionChunk]:
    prefixes: dict[int, _ReasoningPrefix] = {}
    finished = False
    try:
        async for chunk in chunks:
            for choice in chunk.choices:
                if choice.finish_reason:
                    finished = True
                content = choice.delta.content
                if tag and (content or choice.finish_reason):
                    if choice.index not in prefixes:
                        prefixes[choice.index] = _ReasoningPrefix(tag)
                    choice.delta.content = prefixes[choice.index].feed(
                        content or "", final=bool(choice.finish_reason)
                    )
            yield chunk
        if not finished:
            raise ProviderError(
                "Bedrock stream ended before a model stop", provider_name="bedrock"
            )
    finally:
        if close := getattr(chunks, "aclose", None):
            await close()
