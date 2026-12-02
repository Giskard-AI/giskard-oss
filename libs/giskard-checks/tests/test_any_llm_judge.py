"""An LLM judge from giskard-checks, end to end through the opt-in any-llm generator.

Runs against a fake local OpenAI-compatible server, so no API key or network is
needed. Skipped when the optional ``any-llm`` extra is missing.
"""

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from giskard.checks import Groundedness, LLMChatJudge, Trace

pytest.importorskip("any_llm")

from giskard.agents.generators.any_llm_generator import AnyLLMGenerator  # noqa: E402

pytestmark = pytest.mark.any_llm


class FakeServer:
    def __init__(self, content: str) -> None:
        self.requests: list[dict[str, Any]] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(body)
                data = json.dumps(
                    {
                        "id": "chatcmpl-1",
                        "object": "chat.completion",
                        "created": 0,
                        "model": "fake",
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "stop",
                                "message": {
                                    "role": "assistant",
                                    "content": content,
                                    "reasoning": "hidden thoughts",
                                },
                            }
                        ],
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args: Any) -> None:
                pass

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}/v1"
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeServer]:
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")
    srv = FakeServer(json.dumps({"passed": True, "reason": "Supported by context."}))
    yield srv
    srv.close()


async def test_llm_judge_runs_end_to_end_with_any_llm_generator(server: FakeServer):
    judge = LLMChatJudge(
        generator=AnyLLMGenerator(model="openai/fake", api_base=server.url)
    )
    check = Groundedness(
        answer="Paris is in France.",
        context="Paris is the capital of France.",
        judge=judge,
    )

    result = await check.run(Trace())

    assert result.status.value == "pass"
    assert "Supported by context." in (result.message or "")
    request = server.requests[0]
    assert request["model"] == "fake"
    assert request["response_format"]["type"] == "json_schema"
    assert "Paris is the capital of France." in json.dumps(request["messages"])
