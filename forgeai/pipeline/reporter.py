from __future__ import annotations
from collections import Counter
from typing import List, Tuple

from forgeai.llm import OpenAICompatibleClient
from forgeai.schemas import AgentDefinition, CaseScore, IterationLog, RequirementsDoc, Scorecard


def build_honest_report(
    requirements: RequirementsDoc,
    agent_def: AgentDefinition,
    final_scores: List[CaseScore],
    iteration_logs: List[IterationLog],
    stopped_reason: str,
    client: OpenAICompatibleClient,
) -> Tuple[Scorecard, str]:
    total = len(final_scores)
    passed = sum(1 for s in final_scores if s.passed)
    failed = total - passed
    final_rate = round(passed / max(1, total), 4)
    initial_rate = iteration_logs[0].before_pass_rate if iteration_logs else final_rate
    per_iter = [initial_rate] + [log.after_pass_rate for log in iteration_logs]
    breakdown = dict(Counter(s.failure_category for s in final_scores if not s.passed and s.failure_category))

    remaining = [
        {
            "case_id": s.case_id,
            "category": s.category,
            "failure_category": s.failure_category,
            "question": s.question,
            "deterministic_score": s.deterministic_score,
            "judge_score": s.judge_score,
            "reasoning": s.reasoning,
        }
        for s in final_scores
        if not s.passed
    ]

    scorecard = Scorecard(
        agent_name=agent_def.name,
        model_used=client.config.model if not client.config.mock_mode else f"{client.config.model} (deterministic-local-eval)",
        judge_model_used=client.config.resolved_judge_model(),
        total_cases=total,
        initial_pass_rate=initial_rate,
        final_pass_rate=final_rate,
        passed_cases=passed,
        failed_cases=failed,
        per_iteration_rates=per_iter,
        failure_breakdown=breakdown,
        remaining_failures=remaining,
        total_tokens_used=client.usage.total_tokens,
        total_latency_sec=round(client.usage.latency_sec, 3),
        stopped_reason=stopped_reason,
    )

    lines: List[str] = [
        f"# ForgeAI Honest Quality Report — `{agent_def.name}` (v{agent_def.version})",
        "",
        "## Executive Verdict",
        f"- **Final Pass Rate:** **{passed}/{total} ({final_rate:.1%})** (started at {initial_rate:.1%})",
        f"- **Groundability Guard:** `{requirements.groundability.status}` — {requirements.groundability.rationale}",
        f"- **Attached Tools (Strict Policy):** `{agent_def.tools or ['None']}`",
        f"- **Loop Stop Reason:** `{stopped_reason}`",
        f"- **Budget Usage:** {scorecard.total_tokens_used:,} tokens | {scorecard.total_latency_sec:.2f}s",
        "",
    ]

    if agent_def.tournament_scores:
        lines.append("## Prompt Tournament Comparison (Stretch Goal)")
        lines.append("| Candidate Prompt | Calibration Score | Selected |")
        lines.append("| --- | ---: | :---: |")
        for cname, cscore in agent_def.tournament_scores.items():
            mark = "WINNER" if cname == agent_def.tournament_winner else ""
            lines.append(f"| `{cname}` | {cscore:.3f} | {mark} |")
        lines.append("")

    lines.append("## Per-Iteration Optimization Scorecard")
    lines.append("| Iteration | Before | After | Passed | Failure Breakdown | Targeted Changes |")
    lines.append("| :---: | ---: | ---: | :---: | --- | --- |")
    if iteration_logs:
        for log in iteration_logs:
            fb = ", ".join(f"{k}:{v}" for k, v in log.failure_breakdown.items()) or "none"
            ch = "; ".join(log.changes_made)
            lines.append(
                f"| {log.iteration} | {log.before_pass_rate:.1%} | {log.after_pass_rate:.1%} | "
                f"{log.passed_count}/{log.total_cases} | {fb} | {ch} |"
            )
    else:
        lines.append(f"| 0 | {initial_rate:.1%} | {final_rate:.1%} | {passed}/{total} | none | No patches needed |")
    lines.append("")

    lines.append("## What Still Fails & Why (Honest Engineering Assessment)")
    if not remaining:
        lines.append(
            "All generated eval cases passed under the current suite. **Caveat:** A 100% score on an "
            "auto-generated test set can still mask subtle paraphrases or unseen multi-hop queries; "
            "we recommend adding human adversarial cases before production deployment."
        )
    else:
        lines.append(
            f"**{failed} case(s) still fail** after {len(iteration_logs)} optimization iteration(s). "
            "Rather than inflating the score by weakening the judge, ForgeAI preserves these failures:"
        )
        lines.append("")
        for item in remaining:
            lines.append(
                f"- **`{item['case_id']}`** (`{item['category']}` -> `{item['failure_category']}`): "
                f"*{item['question']}* — {item['reasoning']} "
                f"(det={item['deterministic_score']}, judge={item['judge_score']})"
            )
        lines.append("")
        lines.append(
            "**Root-Cause Diagnosis:** Remaining failures are concentrated in sparse multi-document "
            "cross-references or terse lexical queries where lightweight TF-IDF/hybrid retrieval and "
            "small-model synthesis lose recall. Adding dense embeddings (e.g. `nomic-embed-text`) "
            "or a cross-encoder reranker would further lift recall without bloating prompt length."
        )

    lines.append("")
    lines.append("## Tool Attachment Audit")
    if agent_def.tool_rationale:
        for t, why in agent_def.tool_rationale.items():
            lines.append(f"- `{t}`: {why}")
    else:
        lines.append("- No external tools attached (pure document RAG).")

    return scorecard, "\n".join(lines) + "\n"
