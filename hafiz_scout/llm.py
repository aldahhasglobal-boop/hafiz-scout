"""Minimal OpenAI-compatible chat client (stdlib only) for a local Ollama model, with tool calls."""
from __future__ import annotations

import json
import re
import urllib.request


class LLMError(Exception):
    pass


class OllamaChat:
    provider = "ollama"

    def __init__(self, base: str = "http://127.0.0.1:11434/v1", model: str = "qwen3:8b", timeout: int = 300):
        self.base, self.model, self.timeout = base.rstrip("/"), model, timeout

    def chat(self, messages: list, tools: list) -> dict:
        body = {"model": self.model, "messages": messages, "tools": tools, "temperature": 0.1}
        req = urllib.request.Request(f"{self.base}/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode())
        except Exception as exc:  # network, timeout, model not pulled
            raise LLMError(str(exc)) from exc
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = re.sub(r"<think>.*?</think>", "", msg.get("content") or "", flags=re.S).strip()
        return {"content": content, "tool_calls": msg.get("tool_calls") or [], "finish_reason": choice.get("finish_reason"),
                "model": data.get("model", self.model), "usage": data.get("usage") or {}}
