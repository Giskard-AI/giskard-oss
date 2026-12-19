"""Opt-in Bedrock smoke tests. This script sends short, billable requests."""

import argparse
import asyncio
import contextlib
import json
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Any

_CLAUDE = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
_ROUTES = {
    "runtime-invoke": ("bedrock_invoke", _CLAUDE),
    "runtime-converse": ("bedrock", "us.amazon.nova-lite-v1:0"),
    "runtime-chat": ("bedrock_chat", "openai.gpt-oss-20b-1:0"),
    "runtime-responses": ("bedrock_responses", "us.openai.gpt-5.4"),
    "runtime-messages": ("bedrock_messages", _CLAUDE),
    "mantle-chat": ("bedrock_mantle", "openai.gpt-oss-20b"),
    "mantle-responses": ("bedrock_mantle_responses", "openai.gpt-oss-20b"),
    "mantle-messages": ("bedrock_mantle_messages", "anthropic.claude-haiku-4-5"),
}
_VISION_MODELS = {
    "runtime-chat": "us.openai.gpt-5.4",
    "mantle-chat": "openai.gpt-5.4",
    "mantle-responses": "openai.gpt-5.4",
}


def _configure(auth: str, home: str) -> None:
    """Use exactly one credential source in this standalone process."""
    key = "AWS_BEARER_TOKEN_BEDROCK" if auth == "key" else "AWS_PROFILE"
    if not os.environ.get(key):
        raise SystemExit(f"Set {key} to run this smoke test")
    # Resolve the profile files before isolating HOME from SDK caches.
    files = {
        name: str(
            Path(os.environ.get(name, f"~/.aws/{filename}")).expanduser().absolute()
        )
        if auth == "iam"
        else os.devnull
        for name, filename in (
            ("AWS_CONFIG_FILE", "config"),
            ("AWS_SHARED_CREDENTIALS_FILE", "credentials"),
        )
    }
    for name in tuple(os.environ):
        if name != key and name.startswith(
            ("AWS_", "ANTHROPIC_", "OPENAI_", "ANY_LLM_")
        ):
            del os.environ[name]
    os.environ.update(
        files,
        HOME=home,
        AWS_REGION="us-east-1",
        AWS_DEFAULT_REGION="us-east-1",
        AWS_IGNORE_CONFIGURED_ENDPOINT_URLS="true",
        AWS_EC2_METADATA_DISABLED="true",
        AWS_MAX_ATTEMPTS="1",
        GISKARD_TELEMETRY_DISABLED="true",
        OTEL_SDK_DISABLED="true",
        DO_NOT_TRACK="1",
        LITELLM_LOCAL_MODEL_COST_MAP="True",
    )
    logging.disable(logging.CRITICAL)


async def _check(provider: str, model: str, stream: bool, case: str) -> str:
    from any_llm.utils.streaming import aaccumulate_chunks
    from giskard.agents import GenerationParams, LLMGenerator, tool

    generator = LLMGenerator(model=f"{provider}/{model}", retry_policy=None)
    limit = 256 if "openai." in model else 64
    if case == "tool":
        limit = 512 if "gpt-oss" in model else max(limit, 128)
    params = GenerationParams(max_tokens=limit, timeout=30)
    messages: list[Any] = [{"role": "user", "content": "Reply only OK"}]
    if case == "tool":

        @tool
        def lookup(color: str) -> str:
            """Look up a color."""
            raise AssertionError("Smoke tests must never execute tools")

        params.tools = [lookup]
        messages[0]["content"] = (
            'Call lookup with color "blue". Only return the tool call.'
        )
    elif case == "image":
        png = (
            (Path(__file__).parents[1] / "data" / "bedrock-blue.png.b64")
            .read_text()
            .strip()
        )
        messages[0]["content"] = [
            {
                "type": "text",
                "text": "Name only the color in this image. Reply with one English word.",
            },
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{png}"},
            },
        ]
    if stream and case != "tool":
        text = "".join(
            [
                choice.delta.content or ""
                async for chunk in generator.stream(messages, params)
                for choice in chunk.choices
            ]
        )
    else:
        reply = (
            await aaccumulate_chunks(generator.stream(messages, params))
            if stream
            else await generator.complete(messages, params)
        )
        message = reply.choices[0].message
        if case == "tool":
            if (
                not message.tool_calls
                or len(message.tool_calls) != 1
                or message.tool_calls[0].type != "function"
            ):
                return "missing-tool"
            call = message.tool_calls[0].function
            ok = call.name == "lookup" and json.loads(call.arguments) == {
                "color": "blue"
            }
            return "PASS" if ok else "wrong-tool"
        text = message.content or ""
    expected = "blue" if case == "image" else "OK"
    return (
        "PASS"
        if re.fullmatch(expected + r"[.!]?", text.strip(), re.I)
        else "unexpected-text"
    )


async def main(home: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--auth", required=True, choices=["key", "iam"])
    parser.add_argument("--surface", choices=_ROUTES)
    parser.add_argument("--stream", type=int, choices=[0, 1])
    parser.add_argument("--case", choices=["text", "tool", "image"], default="text")
    args = parser.parse_args()
    _configure(args.auth, home)
    modes = [args.stream] if args.stream is not None else [0, 1]
    failed = False
    first = True
    print("surface\tauth\tstream\tmodel\tresult")
    for surface in [args.surface] if args.surface else _ROUTES:
        provider, model = _ROUTES[surface]
        if args.case == "image":
            model = _VISION_MODELS.get(surface, model)
        for mode in modes:
            if not first:
                await asyncio.sleep(6)
            first = False
            with (
                open(os.devnull, "w") as sink,
                contextlib.redirect_stdout(sink),
                contextlib.redirect_stderr(sink),
            ):
                try:
                    result = await asyncio.wait_for(
                        _check(provider, model, bool(mode), args.case), timeout=45
                    )
                except Exception as exc:
                    # Do not print request headers, model output, or response bodies.
                    result = type(exc).__name__
                    status = getattr(exc, "status_code", None)
                    if isinstance(status, int):
                        result += f"-{status}"
            failed |= result != "PASS"
            print(
                surface,
                args.auth,
                mode,
                model,
                result,
                sep="\t",
                flush=True,
            )
    return int(failed)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="giskard-bedrock-") as isolated_home:
        raise SystemExit(asyncio.run(main(isolated_home)))
