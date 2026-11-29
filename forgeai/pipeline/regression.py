from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict

from forgeai.config import ForgeConfig
from forgeai.ingest import load_documents
from forgeai.llm import OpenAICompatibleClient
from forgeai.pipeline.optimizer import evaluate_agent
from forgeai.runner import load_agent_definition
from forgeai.schemas import EvalCase


def run_regression_check(
    agent_path: str | Path,
    eval_set_path: str | Path,
    old_scorecard_path: str | Path,
    new_docs_dir: str | Path,
    config: ForgeConfig,
) -> Dict[str, Any]:
    agent_def = load_agent_definition(agent_path)
    raw_cases = json.loads(Path(eval_set_path).read_text(encoding="utf-8"))
    eval_cases = [EvalCase(**c) for c in raw_cases]
    old_sc = json.loads(Path(old_scorecard_path).read_text(encoding="utf-8"))
    old_failed_ids = {f["case_id"] for f in old_sc.get("remaining_failures", [])}

    docs = load_documents(new_docs_dir)
    client = OpenAICompatibleClient(config)
    new_scores = evaluate_agent(agent_def, eval_cases, new_docs_dir, docs, client)

    new_failed_ids = {s.case_id for s in new_scores if not s.passed}
    newly_broken = sorted(new_failed_ids - old_failed_ids)
    newly_fixed = sorted(old_failed_ids - new_failed_ids)
    new_rate = round(sum(1 for s in new_scores if s.passed) / max(1, len(new_scores)), 4)

    return {
        "old_pass_rate": old_sc.get("final_pass_rate"),
        "new_pass_rate": new_rate,
        "delta": round(new_rate - float(old_sc.get("final_pass_rate", 0.0)), 4),
        "newly_broken_cases": newly_broken,
        "newly_fixed_cases": newly_fixed,
        "total_cases": len(new_scores),
    }
