from __future__ import annotations
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from forgeai.config import ForgeConfig


@dataclass
class LLMUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_sec: float = 0.0
    calls: int = 0

    def add(self, prompt_t: int, comp_t: int, latency: float) -> None:
        self.prompt_tokens += prompt_t
        self.completion_tokens += comp_t
        self.total_tokens += prompt_t + comp_t
        self.latency_sec += latency
        self.calls += 1


class OpenAICompatibleClient:
    """Lightweight OpenAI-compatible client (works with Ollama, Groq, Together, vLLM, OpenAI)."""

    def __init__(self, config: ForgeConfig):
        self.config = config
        self.usage = LLMUsage()

    def chat(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        json_mode: bool = False,
        max_tokens: int = 1200,
    ) -> str:
        t0 = time.perf_counter()
        target_model = model or self.config.model
        temp = self.config.temperature if temperature is None else temperature

        if self.config.mock_mode:
            est_prompt = sum(len(m.get("content", "")) for m in messages) // 4
            est_comp = 120
            self.usage.add(est_prompt, est_comp, time.perf_counter() - t0 + 0.01)
            return json.dumps({"mock": True})

        url = self.config.base_url.rstrip("/") + "/chat/completions"
        payload: Dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": temp,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}", "User-Agent": "ForgeAI/1.0",
            },
            method="POST",
        )

        last_err: Optional[Exception] = None
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=self.config.timeout_sec) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                content = body["choices"][0]["message"]["content"]
                u = body.get("usage", {})
                p_tok = int(u.get("prompt_tokens", sum(len(m["content"]) for m in messages) // 4))
                c_tok = int(u.get("completion_tokens", len(content) // 4))
                self.usage.add(p_tok, c_tok, time.perf_counter() - t0)
                return content
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
                last_err = exc
                time.sleep(15 if "429" in str(exc) else 1.0 * (attempt + 1))

        raise RuntimeError(
            f"LLM call failed after 3 attempts to {url} (model={target_model}): {last_err}"
        )


def extract_json(text: str) -> Any:
    """Robust JSON extractor for small open models that wrap JSON in markdown fences."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        try:
            return json.loads(fence.group(1).strip())
        except json.JSONDecodeError:
            pass
    for start_ch, end_ch in [("{", "}"), ("[", "]")]:
        s = text.find(start_ch)
        e = text.rfind(end_ch)
        if s != -1 and e != -1 and e > s:
            try:
                return json.loads(text[s : e + 1])
            except json.JSONDecodeError:
                pass
    raise ValueError(f"Could not parse JSON from model output: {text[:240]}")
