"""LLM clients. SDKs are imported lazily so the core has no hard dependency on them."""
from __future__ import annotations


class LLMClient:
    name = "base"

    def complete(self, system: str, user: str) -> str:
        raise NotImplementedError


class AnthropicClient(LLMClient):
    """pip install 'rubricless[anthropic]', set ANTHROPIC_API_KEY."""

    def __init__(self, model: str, max_tokens: int = 300):
        import anthropic

        self._client = anthropic.Anthropic()
        self.model = model
        self.max_tokens = max_tokens
        self.name = f"anthropic:{model}:max{max_tokens}"

    def complete(self, system: str, user: str) -> str:
        resp = self._client.messages.create(
            model=self.model, max_tokens=self.max_tokens, temperature=0,
            system=system, messages=[{"role": "user", "content": user}],
        )
        return resp.content[0].text


class OpenAIClient(LLMClient):
    """pip install 'rubricless[openai]', set OPENAI_API_KEY."""

    def __init__(self, model: str):
        from openai import OpenAI

        self._client = OpenAI()
        self.model = model
        self.name = f"openai:{model}"

    def complete(self, system: str, user: str) -> str:
        resp = self._client.chat.completions.create(
            model=self.model, temperature=0,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
        )
        return resp.choices[0].message.content


class OllamaClient(LLMClient):
    """Local models through Ollama's HTTP API. Stdlib only; no SDK needed.

    The host is 127.0.0.1, not localhost: on Windows localhost tries IPv6 first and
    loses about 2 s per call.
    """

    def __init__(self, model: str, host: str = "http://127.0.0.1:11434",
                 think: bool = False, timeout: float = 300, num_ctx: int | None = None):
        self.model, self.host, self.think, self.timeout = model, host.rstrip("/"), think, timeout
        self.num_ctx = num_ctx  # Ollama silently cuts prompts longer than its context
        self.name = f"ollama:{model}:think={think}" + (f":ctx{num_ctx}" if num_ctx else "")

    def complete(self, system: str, user: str) -> str:
        import json
        import urllib.request

        body = {"model": self.model, "stream": False, "think": self.think,
                "options": {"temperature": 0, "seed": 0,
                            **({"num_ctx": self.num_ctx} if self.num_ctx else {})},
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}]}
        req = urllib.request.Request(f"{self.host}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read())["message"]["content"]
