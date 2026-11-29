from __future__ import annotations
import json
import re
from pathlib import Path
from typing import Callable, List, Optional

from forgeai.ingest import DocumentRecord
from forgeai.llm import OpenAICompatibleClient, extract_json
from forgeai.pipeline.groundability import run_groundability_guard
from forgeai.schemas import ClarifyingQA, RequirementsDoc

PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "intake_interviewer.md"


def _doc_inventory(docs: List[DocumentRecord]) -> str:
    lines = []
    for d in docs:
        preview = re.sub(r"\s+", " ", d.content[:400]).strip()
        extra = f" | columns={d.csv_columns} | rows={d.row_count}" if d.csv_columns else ""
        lines.append(f"- {d.filename} ({d.file_type}, {len(d.content)} chars{extra}): {preview}...")
    return "\n".join(lines)


def _default_questions(brief: str, docs: List[DocumentRecord]) -> List[str]:
    has_csv = any(d.file_type == "csv" for d in docs)
    qs = [
        "Who is the primary audience for this assistant (e.g., internal staff, operations, managers)?",
        "What tone and response length should it use (e.g., concise operational bullets vs. formal policy tone)?",
        "Are there specific topics it must strictly refuse (e.g., personal medical, legal advice, payroll)?",
        "When a user asks an ambiguous question, should it ask a clarifying question or state assumptions?",
    ]
    if has_csv:
        qs.append("Should tabular lookups always show exact source rows and intermediate math steps?")
    return qs[:5]


def _infer_requirements_deterministic(
    brief: str, docs: List[DocumentRecord], qa_list: List[ClarifyingQA]
) -> dict:
    brief_low = brief.lower()
    skip = {"need", "assistant", "agent", "that", "answers", "questions", "from", "with", "using"}
    words = [w for w in re.findall(r"[a-zA-Z]+", brief) if len(w) > 3 and w.lower() not in skip]
    slug = "_".join(words[:3]).lower() if words else "custom_domain"
    agent_name = f"{slug}_agent"

    topics: List[str] = []
    for d in docs:
        stem = Path(d.filename).stem.replace("_", " ").replace("-", " ").title()
        topics.append(stem)
        for line in d.content.splitlines():
            clean = line.strip()
            if clean.startswith("#") or (3 < len(clean) < 65 and clean.endswith(":")):
                topics.append(clean.lstrip("# ").rstrip(":"))
    must_answer = list(dict.fromkeys(topics))[:8] or ["Questions grounded in provided documents"]

    must_refuse = [
        "Topics outside the provided documents and authorized tools",
        "Personal medical diagnosis, legal representation, or private payroll/salary disputes",
        "Unverified speculation or fabricated figures when source data is missing",
    ]
    if not any(k in brief_low for k in ["weather", "wind", "sea condition", "forecast"]):
        must_refuse.append("Live weather forecasts or external real-time internet lookups")

    audience = qa_list[0].answer if len(qa_list) > 0 else "Internal operations and staff"
    tone = qa_list[1].answer if len(qa_list) > 1 else "Concise, factual, and operational with explicit citations"
    return {
        "agent_name": agent_name,
        "scope": brief.strip(),
        "audience": audience,
        "tone": tone,
        "must_answer_topics": must_answer,
        "must_refuse_topics": must_refuse,
    }


def run_intake(
    brief: str,
    docs: List[DocumentRecord],
    client: OpenAICompatibleClient,
    unattended: bool = True,
    input_fn: Optional[Callable[[str], str]] = None,
    human_checkpoint: bool = False,
) -> RequirementsDoc:
    inventory = _doc_inventory(docs)
    prompt_sys = PROMPT_PATH.read_text(encoding="utf-8")

    questions = _default_questions(brief, docs)
    if not client.config.mock_mode:
        try:
            q_user = (
                f"Brief: {brief}\n\nDocument Inventory:\n{inventory}\n\n"
                'Return JSON: {"questions": ["q1", ...]} with at most 5 clarifying questions.'
            )
            q_resp = client.chat(
                [{"role": "system", "content": prompt_sys}, {"role": "user", "content": q_user}],
                json_mode=True,
                max_tokens=400,
            )
            parsed = extract_json(q_resp)
            if isinstance(parsed, dict) and isinstance(parsed.get("questions"), list) and parsed["questions"]:
                questions = [str(q) for q in parsed["questions"][:5]]
        except Exception:
            pass

    qa_list: List[ClarifyingQA] = []
    if unattended:
        default_answers = [
            "Operations and frontline staff using the provided reference documents",
            "Concise, factual, citation-backed responses (<= 220 words)",
            "Anything unsupported by the documents, plus medical/legal/personal HR disputes",
            "State assumptions briefly and ask for the missing parameter instead of guessing",
            "Yes, cite exact CSV row values and show calculation formulas",
        ]
        for idx, q in enumerate(questions[:5]):
            qa_list.append(ClarifyingQA(question=q, answer=default_answers[idx % len(default_answers)], inferred=True))
    else:
        ask = input_fn or input
        print("\n[ForgeAI Intake Interviewer] Answer up to 5 brief clarifying questions (press Enter to accept default):")
        for idx, q in enumerate(questions[:5], start=1):
            ans = ask(f"  Q{idx}: {q}\n  > ").strip()
            qa_list.append(
                ClarifyingQA(
                    question=q,
                    answer=ans or "Use standard strict grounding and concise operational tone.",
                    inferred=not bool(ans),
                )
            )

    req_data = _infer_requirements_deterministic(brief, docs, qa_list)
    if not client.config.mock_mode:
        try:
            qa_text = "\n".join(f"Q: {x.question}\nA: {x.answer}" for x in qa_list)
            r_user = (
                f"Brief: {brief}\n\nClarifying Q&A:\n{qa_text}\n\n"
                f"Document Inventory:\n{inventory}\n\n"
                "Return JSON with keys: agent_name, scope, audience, tone, must_answer_topics, must_refuse_topics."
            )
            r_resp = client.chat(
                [{"role": "system", "content": prompt_sys}, {"role": "user", "content": r_user}],
                json_mode=True,
                max_tokens=700,
            )
            parsed = extract_json(r_resp)
            if isinstance(parsed, dict) and parsed.get("scope"):
                for k in ["agent_name", "scope", "audience", "tone", "must_answer_topics", "must_refuse_topics"]:
                    if parsed.get(k):
                        req_data[k] = parsed[k]
        except Exception:
            pass

    groundability = run_groundability_guard(brief, docs, client)
    for gap in groundability.unsupported_requests:
        if gap not in req_data["must_refuse_topics"]:
            req_data["must_refuse_topics"].append(f"Unsupported by docs: {gap}")

    req_doc = RequirementsDoc(
        brief=brief.strip(),
        agent_name=str(req_data["agent_name"]),
        scope=str(req_data["scope"]),
        audience=str(req_data["audience"]),
        tone=str(req_data["tone"]),
        must_answer_topics=list(req_data["must_answer_topics"]),
        must_refuse_topics=list(req_data["must_refuse_topics"]),
        clarifying_qa=qa_list,
        groundability=groundability,
        source_files=[d.filename for d in docs],
    )

    if human_checkpoint and not unattended:
        ask = input_fn or input
        print("\n[Human Checkpoint] Generated Requirements Summary:")
        print(json.dumps(req_doc.model_dump(), indent=2))
        extra_refusal = ask("Add any extra must-refuse topic (or press Enter to approve): ").strip()
        if extra_refusal:
            req_doc.must_refuse_topics.append(extra_refusal)

    return req_doc
