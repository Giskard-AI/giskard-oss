# Amazon Bedrock with Giskard Agents

Install the Bedrock extra and choose a region that hosts the model you want.

```sh
uv add 'giskard-agents[bedrock]'
export AWS_REGION=us-east-1
```

All eight routes support both of these authentication methods.

- For AWS Signature Version 4 (SigV4), use the [AWS credential chain](https://boto3.amazonaws.com/v1/documentation/api/latest/guide/credentials.html).
  A local profile selected with `AWS_PROFILE`, environment credentials or an
  IAM role can supply the credentials.
- For a [Bedrock API key](https://docs.aws.amazon.com/bedrock/latest/userguide/api-keys.html),
  set `AWS_BEARER_TOKEN_BEDROCK` in the process environment. The key takes
  precedence. Unset it to switch back to IAM.

Region selection checks `AWS_REGION`, then `AWS_DEFAULT_REGION`, then the
AWS profile. Keep credentials and endpoints outside saved scenarios. Create
a new generator after changing credentials, endpoint paths or regions.
With a key and an explicit region, Converse ignores stale local profile
selectors. In IAM mode, refresh an expired SSO session outside Giskard.
Runtime Chat and Responses ignore the OpenAI SDK's project and organization
environment variables.

## Pick an API

Use the full string in the last column as the `model` argument to
`giskard.agents.LLMGenerator`. The prefix selects the API and the remainder
passes through as the model or inference profile ID, including any slashes
in an ARN.

| Endpoint | API | Example `model` in `us-east-1` |
| --- | --- | --- |
| Runtime | InvokeModel for Claude | `bedrock_invoke/us.anthropic.claude-haiku-4-5-20251001-v1:0` |
| Runtime | Converse | `bedrock/us.amazon.nova-lite-v1:0` |
| Runtime | Chat Completions | `bedrock_chat/openai.gpt-oss-20b-1:0` |
| Runtime | Responses | `bedrock_responses/us.openai.gpt-5.4` |
| Runtime | Anthropic Messages | `bedrock_messages/us.anthropic.claude-haiku-4-5-20251001-v1:0` |
| Mantle | Chat Completions | `bedrock_mantle/openai.gpt-oss-20b` |
| Mantle | Responses | `bedrock_mantle_responses/openai.gpt-oss-20b` |
| Mantle | Anthropic Messages | `bedrock_mantle_messages/anthropic.claude-haiku-4-5` |

Model IDs, supported features and [IAM permissions](https://docs.aws.amazon.com/bedrock/latest/userguide/endpoints.html)
vary by endpoint. Runtime uses `bedrock:InvokeModel` and
`bedrock:InvokeModelWithResponseStream` for streaming. Mantle uses
`bedrock-mantle:CreateInference`. The Responses routes always send
`store=false` and replay the supplied conversation history.

When you use an application inference profile ARN with Converse, any-llm
can call `GetInferenceProfile` on the regional Bedrock control endpoint
to identify its backing model. Generic AWS endpoint overrides do not
redirect that lookup. Keep the complete ARN, including the slash.

Mantle Chat Completions and Responses select the [model's API path](https://docs.aws.amazon.com/bedrock/latest/userguide/inference-chat-completions.html)
automatically. Hosted models such as [GPT-5.4](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-54.html)
and GPT-6.2 Astra use `/openai/v1`, including the [Daybreak family](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-daybreak-blue-6-sol.html).
[GPT OSS](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-oss-20b.html)
always uses `/v1` on Mantle, even with the hosted GPT override. For GPT OSS
on Runtime use Chat Completions. Runtime Responses rejects GPT OSS.
Other Mantle models default to `/v1`. For another model that requires
`/openai/v1`, set the matching regional URL before creating the generator.

```sh
export AWS_BEDROCK_BASE_URL=https://bedrock-mantle.us-east-1.api.aws/openai/v1
```

Only the two paths on the regional Mantle host are accepted. Unset
`AWS_BEDROCK_BASE_URL` to restore automatic selection. The other six routes use their
own regional AWS endpoints.

## Chat and stream text

```python
import asyncio

from giskard.agents import GenerationParams, LLMGenerator


async def main():
    generator = LLMGenerator(
        model="bedrock/us.amazon.nova-lite-v1:0",
        params=GenerationParams(max_tokens=100),
    )
    chat = await generator.chat("What is a lunar eclipse?").run()
    print(chat.last.content)

    async for chunk in generator.stream([{"role": "user", "content": "Say hello."}]):
        for choice in chunk.choices:
            if choice.delta.content:
                print(choice.delta.content, end="", flush=True)


asyncio.run(main())
```

`complete()` returns an any-llm chat completion. `stream()` yields chat
completion chunks, including text deltas, tool fragments and usage when
available. InvokeModel and Converse automatically select their AWS streaming
operations. Retry and rate-limit middleware wrap opening the stream. An
interrupted stream propagates an error without replaying partial output.
For Nova Lite on Converse and GPT OSS on Chat Completions the adapter
removes leading thinking blocks from visible answers. Tags inside the
answer remain literal text.
Custom middleware that inspects the result should expect an async iterator
when streaming.

## Tools and images

Supply tools with `GenerationParams(tools=[...])`. A workflow can execute
registered tools. When calling `complete()` directly, read
`reply.choices[0].message.tool_calls` and use the matching call ID when
returning a tool result. To assemble streamed calls, pass the stream to
`any_llm.utils.streaming.aaccumulate_chunks`.

Check the final `finish_reason` before using a reply. Require `stop` for
answers and `tool_calls` for tool turns. Responses emits function calls
when the terminal output confirms their complete arguments. Pass the
returned assistant message intact with the tool results so the next
request can replay signed or encrypted reasoning when available.
Treat saved transcripts containing this metadata as sensitive.

Bedrock workflows reject incomplete and filtered turns before running
tools or parsing a judge verdict. Across providers, workflows check tool
IDs, names and arguments for the whole batch before running the first
call. A single malformed call can still be returned to the model for
correction. The workflow cannot undo a tool that fails during execution.

For a vision model, use a base64 data URL in an `image_url` content part.
Choose a model and API that support the requested modalities. For images
on a route that uses GPT OSS in the table above, choose one of these
vision-capable models in `us-east-1`.

| API | Vision model |
| --- | --- |
| Runtime Chat Completions | `bedrock_chat/us.openai.gpt-5.4` |
| Mantle Chat Completions | `bedrock_mantle/openai.gpt-5.4` |
| Mantle Responses | `bedrock_mantle_responses/openai.gpt-5.4` |

The following example uses Claude and sends a local PNG supplied by the caller.

```python
import base64

from giskard.agents import GenerationParams, LLMGenerator, tool


@tool
def lookup(color: str) -> str:
    """Look up a color in the sample palette."""
    return {"blue": "#0000ff", "red": "#ff0000"}.get(color, "unknown")


async def ask_about_image(png: bytes):
    image = base64.b64encode(png).decode("ascii")
    generator = LLMGenerator(model="bedrock_mantle_messages/anthropic.claude-haiku-4-5")
    content = [
        {"type": "text", "text": "Use lookup for the main color in this image."},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}},
    ]
    return await generator.complete(
        [{"role": "user", "content": content}],
        GenerationParams(tools=[lookup], max_tokens=200),
    )
```

## Giskard Checks

If you also use `giskard-checks`, select the any-llm backend explicitly.
The default judge requires structured output. The Nova Lite Converse
example above works for text chat but its any-llm adapter rejects the
judge's `response_format`. This example uses Runtime Responses in
`us-east-1`. Running the judge sends a billable inference request.

```python
import asyncio

from giskard.checks import set_default_generator
from giskard.checks.settings import get_default_judge

set_default_generator("bedrock_responses/us.openai.gpt-5.4", backend="any-llm")
verdict = asyncio.run(
    get_default_judge().judge("Is this answer correct? What is 2+2? Answer: 4.", {})
)
print(verdict.passed)
```

The legacy `giskard.agents.Generator` still uses its own provider registry.

## Verify the integration from a checkout

The any-llm CI job installs the Bedrock extra for the agents package.
To run just the offline SDK and workflow tests locally, include
`giskard-checks` for the saved scenario and judge tests.

```sh
uv run --package giskard-agents --extra bedrock --group test \
  --with-editable libs/giskard-checks pytest libs/giskard-agents/tests/test_bedrock*.py
```

The [manual smoke test](../libs/giskard-agents/tests/functional/bedrock_smoke.py)
sends **billable requests** to `us-east-1`. It isolates one credential
source per process and reports only the route, auth mode, streaming flag,
model and result. Use one of the following commands to make a single call.

```sh
smoke=libs/giskard-agents/tests/functional/bedrock_smoke.py
uv run --package giskard-agents --extra bedrock python "$smoke" --auth key --surface runtime-converse --stream 0
uv run --package giskard-agents --extra bedrock python "$smoke" --auth iam --surface runtime-responses --case tool --stream 1
uv run --package giskard-agents --extra bedrock python "$smoke" --auth key --surface mantle-messages --case image --stream 1
```

The key mode requires `AWS_BEARER_TOKEN_BEDROCK` and disables AWS profile
files. The IAM test requires `AWS_PROFILE` and clears the bearer token.
It preserves `AWS_CONFIG_FILE` and `AWS_SHARED_CREDENTIALS_FILE`, defaulting
to the caller's usual profile files. Both modes run with a temporary home
directory. Profiles that require cached interactive sessions may need
fresh credentials.

`--case text` asks for a short reply. `--case tool` checks the function
name and JSON arguments without executing the tool. `--case image`
checks the color of a synthetic blue PNG. All cases support `--stream 0`
and `--stream 1`. Omitting both `--surface` and `--stream` sends 16 requests
for the selected case and credential source, with a six-second pause between
requests. The full set of three cases and two credential sources sends 96
inference requests.
