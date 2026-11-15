"""LLM clients.

`OllamaLLM`   - local model through the Ollama server (default qwen2.5:7b-instruct).
                Uses Ollama structured outputs (`format=<JSON schema>`) so the
                model can only return JSON that validates against our pydantic
                schema - the single biggest reliability win with small local models.
`ScriptedLLM` - deterministic stand-in used by unit tests and by the eval
                harness's "oracle" mode to validate the harness itself.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

DEFAULT_MODEL = os.environ.get("ASIC_MODEL", "qwen2.5:7b-instruct")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")


class LLM(Protocol):
    model: str

    def chat(self, messages: list[dict], schema: dict | None = None, temperature: float = 0.0) -> str: ...


@dataclass
class OllamaLLM:
    model: str = DEFAULT_MODEL
    host: str = OLLAMA_HOST
    num_ctx: int = 8192
    calls: list[dict] = field(default_factory=list)   # per-call latency/token log for tracing

    def __post_init__(self):
        import ollama
        self._client = ollama.Client(host=self.host)

    def chat(self, messages, schema=None, temperature=0.0) -> str:
        t0 = time.perf_counter()
        resp = self._client.chat(model=self.model, messages=messages, format=schema,
                                 options={"temperature": temperature, "num_ctx": self.num_ctx, "seed": 7})
        msg = resp["message"]["content"]
        self.calls.append({"latency_s": round(time.perf_counter() - t0, 3),
                           "prompt_tokens": resp.get("prompt_eval_count"),
                           "completion_tokens": resp.get("eval_count")})
        return msg

    def available(self) -> tuple[bool, str]:
        try:
            names = [m.get("model") or m.get("name") for m in self._client.list()["models"]]
        except Exception as e:
            return False, f"Ollama not reachable at {self.host}: {e}"
        if not any(n and n.split(":")[0] == self.model.split(":")[0] for n in names):
            return False, f"Model '{self.model}' not pulled. Run: ollama pull {self.model}. Have: {names}"
        return True, "ok"


@dataclass
class ScriptedLLM:
    """Returns canned responses: `responder(messages, schema) -> str`."""
    responder: Callable[[list[dict], dict | None], str]
    model: str = "scripted"
    calls: list[dict] = field(default_factory=list)

    def chat(self, messages, schema=None, temperature=0.0) -> str:
        self.calls.append({"latency_s": 0.0})
        out = self.responder(messages, schema)
        return out if isinstance(out, str) else json.dumps(out)
