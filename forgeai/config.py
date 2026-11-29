from __future__ import annotations
import os
from dataclasses import dataclass


@dataclass
class ForgeConfig:
    base_url: str = os.getenv("FORGEAI_BASE_URL", "http://localhost:11434/v1")
    api_key: str = os.getenv("FORGEAI_API_KEY", "ollama")
    model: str = os.getenv("FORGEAI_MODEL", "llama3.1:8b")
    judge_model: str = os.getenv("FORGEAI_JUDGE_MODEL", "")
    temperature: float = 0.2
    timeout_sec: int = 90
    max_iterations: int = 3
    max_tokens_budget: int = int(os.getenv("FORGEAI_MAX_TOKENS", "45000"))
    max_latency_budget_sec: float = float(os.getenv("FORGEAI_MAX_LATENCY_SEC", "300"))
    min_improvement_delta: float = 0.02
    mock_mode: bool = False

    def resolved_judge_model(self) -> str:
        # Prefer a distinct judge model when configured to mitigate self-preference bias.
        return self.judge_model.strip() or self.model
