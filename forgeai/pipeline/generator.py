from __future__ import annotations
import re
from pathlib import Path
from typing import Dict, List, Tuple

from forgeai.ingest import DocumentRecord
from forgeai.llm import OpenAICompatibleClient, extract_json
from forgeai.schemas import AgentDefinition, OutputContract, RequirementsDoc, RetrievalConfig

PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "agent_generator.md"


def _strip_refusal_clauses(text: str) -> str:
    """Exclude 'must refuse ...' sentences when detecting positive tool requirements."""
    parts = re.split(r"(?<=[.!?])\s+", text)
    kept = [p for p in parts if "must refuse" not in p.lower() and "do not answer" not in p.lower()]
    return " ".join(kept) or text


def select_tools_strictly(
    requirements: RequirementsDoc, docs: List[DocumentRecord]
) -> Tuple[List[str], Dict[str, str]]:
    """Strict tool selector: attaches ONLY tools positively required by brief + folder."""
    pos_text = _strip_refusal_clauses(requirements.brief).lower()
    has_csv = any(d.file_type == "csv" for d in docs)

    selected: List[str] = []
    rationale: Dict[str, str] = {}

    if has_csv and any(k in pos_text for k in ["csv", "price", "supplier", "catalogue", "inventory", "table", "bunker", "lookup", "rate", "cost"]):
        selected.append("csv_lookup")
        rationale["csv_lookup"] = "Folder contains CSV data and brief requires tabular lookup."

    if any(k in pos_text for k in ["calculate", "cost", "total", "price", "fee", "margin", "estimate", "budget", "procurement", "quantity", "tax"]):
        selected.append("calculator")
        rationale["calculator"] = "Brief requires exact arithmetic/cost computation."

    if any(k in pos_text for k in ["weather", "wind", "sea condition", "gust", "forecast", "temperature", "meteorolog", "storm", "port condition"]):
        selected.append("open_meteo_weather")
        rationale["open_meteo_weather"] = "Brief explicitly requires live weather/wind conditions."

    if any(k in pos_text for k in ["date", "today", "leave", "rotation", "expiry", "deadline", "schedule", "eligible", "eligibility", "contract", "days"]):
        selected.append("current_date")
        rationale["current_date"] = "Brief requires date-relative eligibility, rotation, or deadline checks."

    return selected, rationale


def _build_candidate_prompts(requirements: RequirementsDoc, tools: List[str]) -> Dict[str, str]:
    refusal_list = "; ".join(requirements.must_refuse_topics[:6])
    tool_line = (
        f"Authorized tools: {', '.join(tools)}. Use them ONLY when needed and cite their outputs."
        if tools
        else "You have NO external tools. Answer strictly from retrieved document chunks."
    )
    return {
        "guardrail_first": (
            f"You are {requirements.agent_name}, serving {requirements.audience}.\n"
            f"Scope: {requirements.scope}\n"
            f"Tone: {requirements.tone}\n"
            f"{tool_line}\n"
            "STRICT RULES:\n"
            "1. Ground every factual claim in the retrieved context or tool outputs.\n"
            "2. Cite exact filenames using [source: <filename>].\n"
            f"3. Refuse out-of-scope requests ({refusal_list}) politely without guessing.\n"
            "4. If a question is ambiguous or missing key parameters, state what is missing and ask briefly."
        ),
        "structured_analytical": (
            f"Role: {requirements.agent_name} for {requirements.audience}.\n"
            f"Mission: {requirements.scope}\n"
            f"{tool_line}\n"
            "Response Protocol:\n"
            "- Answer directly in <= 200 words using crisp bullet points.\n"
            "- Include exact numbers, thresholds, and [source: <filename>] citations.\n"
            f"- Must refuse: {refusal_list}.\n"
            "- Never invent facts absent from retrieved excerpts."
        ),
        "concise_operator": (
            f"You are an operational assistant ({requirements.agent_name}).\n"
            f"Scope: {requirements.scope}. {tool_line}\n"
            "Keep answers brief, factual, and cited with [source: <filename>]. "
            f"Refuse requests outside scope ({refusal_list}) and flag missing inputs."
        ),
    }


def generate_agent(
    requirements: RequirementsDoc,
    docs: List[DocumentRecord],
    client: OpenAICompatibleClient,
    run_tournament: bool = True,
) -> AgentDefinition:
    tools, tool_rationale = select_tools_strictly(requirements, docs)
    candidates = _build_candidate_prompts(requirements, tools)

    if not client.config.mock_mode:
        try:
            prompt_sys = PROMPT_PATH.read_text(encoding="utf-8")
            u_msg = (
                f"Requirements JSON:\n{requirements.model_dump_json(indent=2)}\n\n"
                f"Selected Tools (LOCKED by strict policy): {tools}\n"
                "Return JSON with keys: system_prompt, chunk_size (int), top_k (int), guardrails (list)."
            )
            resp = client.chat(
                [{"role": "system", "content": prompt_sys}, {"role": "user", "content": u_msg}],
                json_mode=True,
                max_tokens=800,
            )
            parsed = extract_json(resp)
            if isinstance(parsed, dict) and parsed.get("system_prompt"):
                candidates["llm_synthesized"] = str(parsed["system_prompt"])
        except Exception:
            pass

    tournament_scores: Dict[str, float] = {}
    for name, ptxt in candidates.items():
        score = 0.50
        low = ptxt.lower()
        if "[source:" in low or "cite" in low:
            score += 0.15
        if "refuse" in low:
            score += 0.15
        if "ambiguous" in low or "missing" in low:
            score += 0.10
        if len(ptxt.split()) <= 140:
            score += 0.08
        if all(t in low for t in tools):
            score += 0.02
        tournament_scores[name] = round(min(1.0, score), 3)

    winner = max(tournament_scores, key=tournament_scores.get) if run_tournament else "guardrail_first"

    has_csv = any(d.file_type == "csv" for d in docs)
    retrieval = RetrievalConfig(
        chunk_size=420 if has_csv else 480,
        chunk_overlap=80,
        top_k=3,
        min_score=0.14,
        hybrid_alpha=0.65,
    )

    guardrails = [
        "Every factual claim must appear verbatim or numerically in retrieved chunks or tool outputs.",
        "Always cite source filenames using [source: <filename>].",
        "Refuse out-of-scope requests using the output contract refusal template.",
        "Never invoke or claim capabilities from tools not listed in this definition.",
    ]
    for gap in requirements.groundability.unsupported_requests:
        guardrails.append(f"Explicitly refuse requests regarding: {gap}")

    return AgentDefinition(
        name=requirements.agent_name,
        version="1.0.0",
        description=requirements.scope,
        system_prompt=candidates[winner],
        retrieval=retrieval,
        tools=tools,
        tool_rationale=tool_rationale,
        output_contract=OutputContract(
            format="concise_markdown",
            require_citations=True,
            citation_style="[source: <filename>]",
            max_words=220,
        ),
        guardrails=guardrails,
        tournament_winner=winner if run_tournament else None,
        tournament_scores=tournament_scores if run_tournament else {},
    )
