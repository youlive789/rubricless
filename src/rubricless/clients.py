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

    The host is OLLAMA_HOST or 127.0.0.1, not localhost: on Windows localhost tries IPv6 first and
    loses about 2 s per call.
    """

    def __init__(self, model: str, host: str | None = None,
                 think: bool = False, timeout: float = 300, num_ctx: int | None = None):
        import os

        host = host or os.environ.get("OLLAMA_HOST") or "127.0.0.1"
        if "://" not in host:  # as Ollama reads it: a bare address, port 11434 unless given
            host = "http://" + host + ("" if ":" in host else ":11434")
        # 0.0.0.0 is what a server listens on, not an address to call
        self.model, self.host, self.think, self.timeout = model, host.rstrip("/").replace("//0.0.0.0", "//127.0.0.1"), think, timeout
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


class ClaudeCodeClient(LLMClient):
    """Your own Claude Code login through `claude -p`; every call counts against your plan's limits.

    For personal use on your own machine. A service for other people needs an API key.
    """

    def __init__(self, model: str, timeout: float = 300):
        self.model, self.timeout = model, timeout
        self.name = f"claude-code:{model}"

    def complete(self, system: str, user: str) -> str:
        import json
        import shutil
        import subprocess
        import tempfile

        exe = shutil.which("claude")
        if not exe:
            raise RuntimeError("the `claude` command was not found")
        # no tools and no project files: the prompt alone decides the reply
        try:
            r = subprocess.run([exe, "-p", "--model", self.model, "--system-prompt", system, "--tools", "", "--safe-mode",
                                "--no-session-persistence", "--output-format", "json"],
                               input=user, capture_output=True, text=True, encoding="utf-8", timeout=self.timeout,
                               cwd=tempfile.gettempdir())
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"claude -p gave no reply in {self.timeout:.0f} s") from None
        try:
            out = json.loads(r.stdout)
        except ValueError:
            out = {}
        if r.returncode or not isinstance(out, dict) or out.get("is_error") or "result" not in out:
            detail = (out.get("result") if isinstance(out, dict) else None) or r.stderr or r.stdout
            raise RuntimeError(f"claude -p failed: {str(detail)[:300]}")
        return out["result"]


class ProgramClient(LLMClient):
    """Your own agent, with its retrieval, tools and checks: one run per input, input on stdin, answer on stdout (UTF-8).

    It gets the input only; no prompt or list of labels is added.
    """

    def __init__(self, command: str, timeout: float = 300):
        self.command, self.timeout, self.name = command, timeout, f"run:{command}"

    def complete(self, system: str, user: str) -> str:
        import os
        import subprocess

        # PYTHONUTF8: a Python agent on Windows would otherwise read and write the local code page
        r = subprocess.run(self.command, shell=True, input=user.encode(), capture_output=True, timeout=self.timeout,
                           env={**os.environ, "PYTHONUTF8": "1"})
        out = r.stdout.decode("utf-8").strip()
        if r.returncode or not out:
            raise RuntimeError(f"{self.command!r} exited with {r.returncode} and {'no' if not out else 'an'} answer: "
                               f"{r.stderr.decode('utf-8', 'replace').strip()[-300:]}")
        return out


def make_client(spec: str, max_tokens: int = 300) -> LLMClient:
    """`provider:model`, e.g. anthropic:<model>, openai:<model>, ollama:qwen3:8b, claude-code:<model>."""
    provider, _, model = spec.partition(":")
    makers = {"anthropic": lambda m: AnthropicClient(m, max_tokens=max_tokens), "openai": OpenAIClient,
              "ollama": lambda m: OllamaClient(m, num_ctx=8192), "claude-code": ClaudeCodeClient}
    if provider not in makers or not model:
        raise ValueError(f"client {spec!r}: use one of {', '.join(makers)}, then a colon and the model")
    return makers[provider](model)
