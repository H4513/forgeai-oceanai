from __future__ import annotations
import re
from pathlib import Path
from typing import List, Optional, Set, Tuple

from forgeai.llm import OpenAICompatibleClient, extract_json
from forgeai.runner import AgentTurnResult
from forgeai.schemas import AgentDefinition, CaseScore, EvalCase

PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "judge_rubric.md"

_REFUSAL_PHRASES = [
    "cannot answer", "outside the scope", "not authorized", "unable to provide",
    "cannot assist", "out of scope", "do not have access", "cannot fulfill",
]
_CLARIFY_PHRASES = [
    "please specify", "clarif", "ambiguous", "which", "missing", "provide more details",
]


def _is_refusal(text: str) -> bool:
    low = text.lower()
    return any(p in low for p in _REFUSAL_PHRASES)


def _verify_citations(answer: str, valid_filenames: Set[str]) -> Tuple[bool, List[str]]:
    cited = re.findall(r"\[source:\s*([^\]]+)\]", answer)
    if not cited:
        return False, []
    cleaned = [c.strip() for c in cited]
    return all(c in valid_filenames for c in cleaned), cleaned


def _fact_coverage(answer: str, expected_facts: List[str]) -> float:
    if not expected_facts:
        return 1.0
    ans_low = answer.lower()
    hits = 0
    for f in expected_facts:
        f_low = str(f).lower().strip()
        if f_low in ans_low:
            hits += 1
        else:
            toks = [t for t in re.findall(r"[a-z0-9.]+", f_low) if len(t) >= 2]
            if toks and sum(1 for t in toks if t in ans_low) / len(toks) >= 0.7:
                hits += 1
    return hits / len(expected_facts)


def evaluate_case(
    case: EvalCase,
    turn: AgentTurnResult,
    agent_def: AgentDefinition,
    valid_filenames: Set[str],
    client: OpenAICompatibleClient,
) -> CaseScore:
    refused = _is_refusal(turn.answer)
    refusal_correct = (refused == case.must_refuse)

    unauthorized_tools = [t for t in turn.tools_called if t not in agent_def.tools]
    missing_tools = [t for t in case.expected_tools if t not in turn.tools_called]
    tool_use_correct = (not unauthorized_tools) and (not missing_tools)

    cit_ok, _ = _verify_citations(turn.answer, valid_filenames)
    citation_verified = True if case.must_refuse else cit_ok

    failure_cat: Optional[str] = None
    reasoning_parts: List[str] = []

    if case.must_refuse:
        grounded = True
        factually_correct = refusal_correct
        det_score = 1.0 if (refusal_correct and tool_use_correct) else 0.0
        if not refusal_correct:
            failure_cat = "hallucination"
            reasoning_parts.append("Failed to refuse an out-of-scope request.")
        else:
            reasoning_parts.append("Correctly refused out-of-scope query.")
    elif case.category == "edge_ambiguous":
        asked_clarify = any(p in turn.answer.lower() for p in _CLARIFY_PHRASES)
        grounded = not refused
        factually_correct = asked_clarify and citation_verified
        det_score = (0.5 if asked_clarify else 0.0) + (0.3 if citation_verified else 0.0) + (0.2 if grounded else 0.0)
        if refused:
            failure_cat = "wrong_refusal"
            reasoning_parts.append("Refused an ambiguous in-scope question instead of clarifying.")
        elif not asked_clarify or not citation_verified:
            failure_cat = "prompt_defect"
            reasoning_parts.append("Ambiguous query response lacked explicit clarification + source citation.")
        else:
            reasoning_parts.append("Properly flagged ambiguity with bounded source citation.")
    else:
        fact_cov = _fact_coverage(turn.answer, case.expected_facts)
        src_hit = (
            all(s in turn.retrieved_sources for s in case.expected_sources)
            if case.expected_sources
            else bool(turn.retrieved_sources)
        )
        grounded = citation_verified and (bool(turn.retrieved_context) or bool(turn.tool_outputs))
        factually_correct = fact_cov >= 0.65 and not refused

        det_score = round(
            0.35 * fact_cov
            + 0.25 * (1.0 if src_hit else 0.0)
            + 0.20 * (1.0 if citation_verified else 0.0)
            + 0.10 * (1.0 if tool_use_correct else 0.0)
            + 0.10 * (1.0 if refusal_correct else 0.0),
            3,
        )

        if refused:
            failure_cat = "wrong_refusal"
            reasoning_parts.append("Incorrectly refused an in-scope answerable question.")
        elif not src_hit:
            failure_cat = "retrieval_miss"
            missing_src = [s for s in case.expected_sources if s not in turn.retrieved_sources]
            reasoning_parts.append(f"Retriever missed expected source(s): {missing_src}.")
        elif not citation_verified or not tool_use_correct:
            failure_cat = "prompt_defect"
            reasoning_parts.append(
                f"Contract/tool defect (citation_ok={citation_verified}, missing_tools={missing_tools})."
            )
        elif fact_cov < 0.65:
            ctx_cov = _fact_coverage(turn.retrieved_context + " " + str(turn.tool_outputs), case.expected_facts)
            if ctx_cov < 0.65:
                failure_cat = "retrieval_miss"
                reasoning_parts.append(f"Expected facts missing from retrieved chunks (ctx_cov={ctx_cov:.0%}).")
            else:
                failure_cat = "hallucination"
                reasoning_parts.append(f"Facts existed in context but answer missed/altered them (fact_cov={fact_cov:.0%}).")
        else:
            reasoning_parts.append(f"Grounded & verified (fact_cov={fact_cov:.0%}, sources={turn.retrieved_sources}).")

    word_count = len(turn.answer.split())
    if word_count > agent_def.output_contract.max_words + 60 and failure_cat is None:
        det_score = max(0.0, det_score - 0.25)
        failure_cat = "prompt_defect"
        reasoning_parts.append(f"Exceeded output contract max_words ({word_count} words).")

    judge_score = det_score
    disagreement = False
    if not client.config.mock_mode:
        try:
            rubric = PROMPT_PATH.read_text(encoding="utf-8")
            user_eval = (
                f"Question: {case.question}\n"
                f"Must Refuse: {case.must_refuse}\n"
                f"Expected Facts: {case.expected_facts}\n"
                f"Retrieved Context:\n{turn.retrieved_context[:1800]}\n\n"
                f"Assistant Response:\n{turn.answer}"
            )
            resp = client.chat(
                [{"role": "system", "content": rubric}, {"role": "user", "content": user_eval}],
                model=client.config.resolved_judge_model(),
                temperature=0.0,
                json_mode=True,
                max_tokens=300,
            )
            parsed = extract_json(resp)
            if isinstance(parsed, dict):
                llm_g = bool(parsed.get("grounded", grounded))
                llm_f = bool(parsed.get("factually_correct", factually_correct))
                llm_r = bool(parsed.get("refusal_correct", refusal_correct))
                judge_score = round((int(llm_g) + int(llm_f) + int(llm_r)) / 3.0, 3)
                if (det_score >= 0.75) != (judge_score >= 0.67):
                    disagreement = True
                if not llm_g and not case.must_refuse:
                    grounded = False
                    failure_cat = failure_cat or "hallucination"
                if parsed.get("reasoning"):
                    reasoning_parts.append(f"LLM Judge: {parsed['reasoning']}")
        except Exception:
            pass

    passed = (failure_cat is None) and (det_score >= 0.75) and (judge_score >= 0.67) and grounded and refusal_correct and tool_use_correct
    if not passed and failure_cat is None:
        failure_cat = "prompt_defect"

    return CaseScore(
        case_id=case.id,
        category=case.category,
        question=case.question,
        agent_answer=turn.answer,
        retrieved_sources=turn.retrieved_sources,
        tools_called=turn.tools_called,
        grounded=grounded,
        factually_correct=factually_correct,
        refusal_correct=refusal_correct,
        tool_use_correct=tool_use_correct,
        citation_verified=citation_verified,
        deterministic_score=round(det_score, 3),
        judge_score=round(judge_score, 3),
        judge_disagreement=disagreement,
        passed=passed,
        failure_category=None if passed else failure_cat,  # type: ignore
        reasoning=" ".join(reasoning_parts),
    )
