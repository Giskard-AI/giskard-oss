"""GISKARD_CHECKS_DEFAULT_MODEL=azure_ai/... works with the opt-in any-llm generator."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from giskard.checks import get_default_generator, set_default_generator
from giskard.checks import settings as checks_settings
from giskard.llm.types import UserMessage

pytest.importorskip("any_llm")

from giskard.agents.generators import AnyLLMGenerator  # noqa: E402


async def test_default_model_env_with_any_llm_generator(
    monkeypatch: pytest.MonkeyPatch,
):
    seen: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers["Content-Length"])
            seen.append(json.loads(self.rfile.read(length)))
            body = json.dumps(
                {
                    "id": "1",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "fake",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "ok"},
                        }
                    ],
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    port = httpd.server_address[1]
    monkeypatch.setenv("GISKARD_CHECKS_DEFAULT_MODEL", "azure_ai/gpt-4.1-nano")
    monkeypatch.setenv("AZURE_AI_API_KEY", "fake-key")
    monkeypatch.setenv("AZURE_AI_ENDPOINT", f"http://127.0.0.1:{port}")
    set_default_generator(
        AnyLLMGenerator(model=checks_settings.get_settings().default_model)
    )
    try:
        response = await get_default_generator().complete([UserMessage(content="hi")])
    finally:
        monkeypatch.setattr(checks_settings, "_default_generator", None)
        httpd.shutdown()
        httpd.server_close()

    assert response.choices[0].message.content == "ok"
    assert seen[0]["model"] == "gpt-4.1-nano"
