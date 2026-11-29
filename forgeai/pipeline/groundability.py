from __future__ import annotations
import re
from pathlib import Path
from typing import List

from forgeai.ingest import DocumentRecord
from forgeai.llm import OpenAICompatibleClient, extract_json
from forgeai.schemas import GroundabilityReport

PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "groundability_guard.md"

_UNSUPPORTED_SIGNALS = {
    "live stock price": ["stock", "nasdaq", "share price", "ticker"],
    "send emails or modify databases": ["send email", "delete record", "update database", "approve payment"],
    "medical diagnosis": ["diagnose", "prescribe medication", "medical treatment"],
    "personal payroll / bank account changes": ["change bank account", "salary hike", "tax filing"],
}


def run_groundability_guard(
    brief: str,
    docs: List[DocumentRecord],
    client: OpenAICompatibleClient,
) -> GroundabilityReport:
    if not docs:
        return GroundabilityReport(
            status="BLOCK",
            supported_topics=[],
            unsupported_requests=["All brief requests — document folder is empty"],
            document_gaps=["No readable PDF, CSV, TXT, or MD files found in folder"],
            rationale="Cannot build a grounded agent without source documents.",
        )

    corpus_low = " ".join(d.content.lower() for d in docs)
    brief_low = brief.lower()

    stop = {
        "need", "agent", "assistant", "that", "answers", "questions", "using", "from",
        "with", "about", "staff", "should", "must", "only", "refuse", "requests",
        "live", "today", "relative", "their", "this", "including", "against",
    }
    brief_terms = [w for w in re.findall(r"[a-z]{4,}", brief_low) if w not in stop]
    supported = sorted({w for w in brief_terms if w in corpus_low})

    unsupported_requests: List[str] = []
    document_gaps: List[str] = []

    for label, triggers in _UNSUPPORTED_SIGNALS.items():
        if any(t in brief_low for t in triggers) and "refuse" not in brief_low and not any(t in corpus_low for t in triggers):
            unsupported_requests.append(label)
            document_gaps.append(f"Brief mentions '{label}', but no backing policy/data exists in docs.")

    if any(k in brief_low for k in ["csv", "price list", "catalogue", "inventory table"]) and not any(
        d.file_type == "csv" for d in docs
    ):
        unsupported_requests.append("Tabular CSV/catalogue lookup")
        document_gaps.append("Brief references tabular price/catalogue data, but no CSV file was provided.")

    coverage = len(supported) / max(1, len(set(brief_terms)))
    if coverage < 0.20:
        status = "BLOCK"
        document_gaps.append(f"Low domain overlap ({coverage:.0%}) between brief and documents; high hallucination risk.")
    elif unsupported_requests or coverage < 0.45:
        status = "WARN"
    else:
        status = "PASS"

    rationale = (
        f"Deterministic coverage check matched {len(supported)}/{max(1, len(set(brief_terms)))} "
        f"domain terms ({coverage:.0%}) across {len(docs)} document(s)."
    )

    if not client.config.mock_mode:
        try:
            prompt_sys = PROMPT_PATH.read_text(encoding="utf-8")
            excerpts = "\n\n".join(f"### {d.filename}\n{d.content[:900]}" for d in docs[:5])
            resp = client.chat(
                [
                    {"role": "system", "content": prompt_sys},
                    {"role": "user", "content": f"Brief: {brief}\n\nDocuments:\n{excerpts}"},
                ],
                json_mode=True,
                max_tokens=500,
            )
            parsed = extract_json(resp)
            if isinstance(parsed, dict) and parsed.get("status") in {"PASS", "WARN", "BLOCK"}:
                rank = {"PASS": 0, "WARN": 1, "BLOCK": 2}
                if rank[parsed["status"]] > rank[status]:
                    status = parsed["status"]
                unsupported_requests = list(dict.fromkeys(unsupported_requests + parsed.get("unsupported_requests", [])))
                document_gaps = list(dict.fromkeys(document_gaps + parsed.get("document_gaps", [])))
                if parsed.get("rationale"):
                    rationale = f"{rationale} LLM guard: {parsed['rationale']}"
        except Exception:
            pass

    return GroundabilityReport(
        status=status,
        supported_topics=supported[:12],
        unsupported_requests=unsupported_requests,
        document_gaps=document_gaps,
        rationale=rationale,
    )
