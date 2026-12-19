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
