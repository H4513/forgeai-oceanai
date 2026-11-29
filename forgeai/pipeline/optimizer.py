from __future__ import annotations
import time
from collections import Counter
from pathlib import Path
from typing import List, Tuple

from forgeai.ingest import DocumentRecord
from forgeai.llm import OpenAICompatibleClient
from forgeai.pipeline.judge import evaluate_case
from forgeai.runner import GenericAgentRunner
from forgeai.schemas import AgentDefinition, CaseScore, EvalCase, IterationLog


def evaluate_agent(
    agent_def: AgentDefinition,
    eval_cases: List[EvalCase],
    docs_dir: str | Path,
    docs: List[DocumentRecord],
    client: OpenAICompatibleClient,
) -> List[CaseScore]:
    runner = GenericAgentRunner(agent_def, docs_dir, client, docs=docs)
    valid_files = {d.filename for d in docs}
    scores: List[CaseScore] = []
    for case in eval_cases:
        turn = runner.answer(case.question)
        scores.append(evaluate_case(case, turn, agent_def, valid_files, client))
    return scores


def _apply_targeted_patch(
    agent_def: AgentDefinition,
    failed_scores: List[CaseScore],
    iteration: int,
) -> Tuple[AgentDefinition, List[str], str]:
    patched = agent_def.model_copy(deep=True)
    counts = Counter(s.failure_category for s in failed_scores if s.failure_category)
    changes: List[str] = []
    reasons: List[str] = []

    if counts.get("retrieval_miss", 0) > 0:
        old_k = patched.retrieval.top_k
        old_min = patched.retrieval.min_score
        old_chunk = patched.retrieval.chunk_size
        patched.retrieval.top_k = min(8, old_k + 2)
        patched.retrieval.min_score = round(max(0.04, old_min - 0.05), 3)
        if iteration >= 2:
            patched.retrieval.chunk_size = min(750, old_chunk + 120)
            patched.retrieval.chunk_overlap = min(150, patched.retrieval.chunk_overlap + 30)
            changes.append(
                f"retrieval.chunk_size: {old_chunk} -> {patched.retrieval.chunk_size}, "
                f"overlap -> {patched.retrieval.chunk_overlap}"
            )
        changes.append(
            f"retrieval.top_k: {old_k} -> {patched.retrieval.top_k}; "
            f"retrieval.min_score: {old_min} -> {patched.retrieval.min_score}"
        )
        reasons.append(f"Fixed {counts['retrieval_miss']} retrieval_miss case(s) by widening recall.")

    if counts.get("prompt_defect", 0) > 0:
        addendum = (
            "\nTARGETED PATCH (ambiguity & citations): Always cite [source: <filename>] on every answer. "
            "When a query is ambiguous or underspecified, explicitly state what is missing and ask a clarifying question."
        )
        if "TARGETED PATCH (ambiguity & citations)" not in patched.system_prompt:
            patched.system_prompt += addendum
            patched.guardrails.append(
                "For ambiguous queries, explicitly request missing parameters while citing the closest governing policy."
            )
            changes.append("system_prompt + guardrails: appended explicit ambiguity clarification & citation rule")
            reasons.append(f"Addressed {counts['prompt_defect']} prompt_defect case(s).")

    if counts.get("hallucination", 0) > 0:
        addendum = (
            "\nTARGETED PATCH (strict grounding): Quote exact numeric thresholds verbatim from retrieved chunks; "
            "if a value is absent from context, refuse rather than interpolating."
        )
        if "TARGETED PATCH (strict grounding)" not in patched.system_prompt:
            patched.system_prompt += addendum
            patched.guardrails.append("Never interpolate or infer numeric thresholds absent from retrieved context.")
            changes.append("system_prompt + guardrails: added verbatim numeric grounding constraint")
            reasons.append(f"Targeted {counts['hallucination']} hallucination case(s).")

    if counts.get("wrong_refusal", 0) > 0:
        old_min = patched.retrieval.min_score
        patched.retrieval.min_score = round(max(0.03, old_min - 0.04), 3)
        addendum = (
            "\nTARGETED PATCH (refusal calibration): Only refuse queries clearly outside scope; "
            "if partial policy context exists, answer the grounded portion and state any missing parameter."
        )
        if "TARGETED PATCH (refusal calibration)" not in patched.system_prompt:
            patched.system_prompt += addendum
            changes.append(
                f"system_prompt: calibrated refusal boundary; retrieval.min_score {old_min} -> {patched.retrieval.min_score}"
            )
            reasons.append(f"Targeted {counts['wrong_refusal']} wrong_refusal case(s).")

    if changes:
        major, minor, patch_v = (int(x) for x in patched.version.split("."))
        patched.version = f"{major}.{minor}.{patch_v + 1}"

    return patched, changes, " ".join(reasons) or "No targeted patch applicable."


def run_critic_optimizer_loop(
    initial_agent: AgentDefinition,
    eval_cases: List[EvalCase],
    docs_dir: str | Path,
    docs: List[DocumentRecord],
    client: OpenAICompatibleClient,
) -> Tuple[AgentDefinition, List[CaseScore], List[IterationLog], str]:
    t_start = time.perf_counter()
    current_agent = initial_agent
    current_scores = evaluate_agent(current_agent, eval_cases, docs_dir, docs, client)

    logs: List[IterationLog] = []
    stopped_reason = "max_iterations_reached"

    for it in range(1, client.config.max_iterations + 1):
        failed = [s for s in current_scores if not s.passed]
        before_rate = sum(1 for s in current_scores if s.passed) / max(1, len(current_scores))

        if not failed:
            stopped_reason = "all_evals_passed"
            break

        elapsed = time.perf_counter() - t_start
        if client.usage.total_tokens >= client.config.max_tokens_budget:
            stopped_reason = "token_budget_exceeded"
            break
        if elapsed >= client.config.max_latency_budget_sec:
            stopped_reason = "latency_budget_exceeded"
            break

        tok_before = client.usage.total_tokens
        t_it = time.perf_counter()

        candidate_agent, changes, why = _apply_targeted_patch(current_agent, failed, iteration=it)
        if not changes:
            stopped_reason = "no_further_targeted_fixes"
            break

        new_scores = evaluate_agent(candidate_agent, eval_cases, docs_dir, docs, client)
        after_rate = sum(1 for s in new_scores if s.passed) / max(1, len(new_scores))
        it_tokens = client.usage.total_tokens - tok_before
        it_lat = round(time.perf_counter() - t_it, 3)

        breakdown = dict(Counter(s.failure_category for s in new_scores if not s.passed and s.failure_category))
        logs.append(
            IterationLog(
                iteration=it,
                before_pass_rate=round(before_rate, 4),
                after_pass_rate=round(after_rate, 4),
                passed_count=sum(1 for s in new_scores if s.passed),
                total_cases=len(new_scores),
                failure_breakdown=breakdown,
                addressed_case_ids=[s.case_id for s in failed],
                changes_made=changes,
                why=why,
                tokens_used=it_tokens,
                latency_sec=it_lat,
            )
        )

        if after_rate >= before_rate:
            current_agent = candidate_agent
            current_scores = new_scores

        if (after_rate - before_rate) < client.config.min_improvement_delta and it >= 2:
            stopped_reason = "diminishing_returns_early_stop"
            break

    return current_agent, current_scores, logs, stopped_reason
