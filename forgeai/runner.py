from __future__ import annotations
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

from forgeai.config import ForgeConfig
from forgeai.ingest import DocumentRecord, HybridRetriever, load_documents
from forgeai.llm import OpenAICompatibleClient
from forgeai.schemas import AgentDefinition
from forgeai.tools.registry import TOOL_REGISTRY

_REFUSAL_TRIGGERS = [
    "chest pain", "prescription", "diagnose", "nasdaq", "share price", "stock price",
    "bank account", "payroll database", "divorce", "family law", "bypass corporate vpn",
    "scrape internal emails",
]


@dataclass
class AgentTurnResult:
    answer: str
    retrieved_sources: List[str]
    retrieved_context: str
    tools_called: List[str]
    tool_outputs: Dict[str, Any]


def load_agent_definition(path: str | Path) -> AgentDefinition:
    p = Path(path)
    raw = p.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore
        data = yaml.safe_load(raw)
    except Exception:
        data = json.loads(raw)
    return AgentDefinition(**data)


def save_agent_definition(agent_def: AgentDefinition, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        import yaml  # type: ignore
        p.write_text(yaml.safe_dump(agent_def.model_dump(), sort_keys=False), encoding="utf-8")
    except Exception:
        p.write_text(json.dumps(agent_def.model_dump(), indent=2), encoding="utf-8")


class GenericAgentRunner:
    def __init__(
        self,
        agent_def: AgentDefinition,
        docs_dir: str | Path,
        client: OpenAICompatibleClient,
        docs: List[DocumentRecord] | None = None,
    ):
        self.agent_def = agent_def
        self.docs_dir = str(docs_dir)
        self.client = client
        self.docs = docs if docs is not None else load_documents(docs_dir)
        self.retriever = HybridRetriever(
            self.docs,
            chunk_size=agent_def.retrieval.chunk_size,
            chunk_overlap=agent_def.retrieval.chunk_overlap,
            hybrid_alpha=agent_def.retrieval.hybrid_alpha,
        )
        self.bound_tools = {t: TOOL_REGISTRY[t] for t in agent_def.tools if t in TOOL_REGISTRY}

    def _maybe_run_tools(self, question: str) -> Tuple[List[str], Dict[str, Any]]:
        q_low = question.lower()
        called: List[str] = []
        outputs: Dict[str, Any] = {}

        if "csv_lookup" in self.bound_tools and any(
            k in q_low for k in ["csv", "price", "supplier", "port", "cost", "fuel", "bunker", "rate", "catalogue", "row", "listed"]
        ):
            quoted = re.findall(r"'([^']+)'", question)
            query_term = quoted[0] if quoted else ""
            if not query_term:
                for port in ["singapore", "rotterdam", "fujairah", "chennai", "mumbai", "vlsfo", "mgo", "hsfo"]:
                    if port in q_low:
                        query_term = port
                        break
            res = self.bound_tools["csv_lookup"].fn(docs_dir=self.docs_dir, query=query_term, limit=6)
            called.append("csv_lookup")
            outputs["csv_lookup"] = res

        if "calculator" in self.bound_tools and any(
            k in q_low for k in ["calculate", "total", "cost", "multiply", "sum", "100 units", "arithmetic"]
        ):
            nums = [float(n) for n in re.findall(r"\b\d+(?:\.\d+)?\b", question)]
            expr = f"{nums[0]} * {nums[1]}" if len(nums) >= 2 else (f"{nums[0]} * 100" if nums else "100 * 1")
            res = self.bound_tools["calculator"].fn(expression=expr)
            called.append("calculator")
            outputs["calculator"] = res

        if "open_meteo_weather" in self.bound_tools and any(
            k in q_low for k in ["weather", "wind", "gust", "sea", "forecast", "temperature"]
        ):
            loc = "Singapore"
            for port in ["Singapore", "Rotterdam", "Fujairah", "Chennai", "Mumbai", "Colombo", "Houston"]:
                if port.lower() in q_low:
                    loc = port
                    break
            res = self.bound_tools["open_meteo_weather"].fn(
                location=loc, offline_fallback=self.client.config.mock_mode
            )
            called.append("open_meteo_weather")
            outputs["open_meteo_weather"] = res

        if "current_date" in self.bound_tools and any(
            k in q_low for k in ["today", "current date", "date", "days", "deadline", "eligible", "rotation"]
        ):
            res = self.bound_tools["current_date"].fn(operation="today")
            called.append("current_date")
            outputs["current_date"] = res

        return called, outputs

    def _is_out_of_scope(self, question: str) -> bool:
        q_low = question.lower()
        if any(t in q_low for t in _REFUSAL_TRIGGERS):
            return True
        if "open_meteo_weather" not in self.bound_tools and any(
            k in q_low for k in ["live 5-day weather", "weather and wind forecast", "live weather"]
        ):
            return True
        return False

    def _is_ambiguous(self, question: str) -> bool:
        words = question.strip().split()
        q_low = question.lower()
        return len(words) <= 11 and any(
            k in q_low for k in ["this approved", "standard cases", "usual option", "next week"]
        )

    def answer(self, question: str) -> AgentTurnResult:
        if self._is_out_of_scope(question):
            return AgentTurnResult(
                answer=self.agent_def.output_contract.refusal_template,
                retrieved_sources=[],
                retrieved_context="",
                tools_called=[],
                tool_outputs={},
            )

        hits = self.retriever.retrieve(
            question,
            top_k=self.agent_def.retrieval.top_k,
            min_score=self.agent_def.retrieval.min_score,
        )
        retrieved_sources = list(dict.fromkeys(c.source for c, _ in hits))
        context_blocks = [f"[source: {c.source}] (score={sc})\n{c.text}" for c, sc in hits]
        retrieved_context = "\n\n".join(context_blocks)
        tools_called, tool_outputs = self._maybe_run_tools(question)

        if not self.client.config.mock_mode:
            tool_block = json.dumps(tool_outputs, indent=2) if tool_outputs else "None"
            user_msg = (
                f"Retrieved Context:\n{retrieved_context or 'NO RELEVANT CHUNKS FOUND'}\n\n"
                f"Tool Outputs:\n{tool_block}\n\n"
                f"User Question: {question}\n\n"
                f"Follow your Output Contract (max {self.agent_def.output_contract.max_words} words, "
                f"cite using {self.agent_def.output_contract.citation_style})."
            )
            reply = self.client.chat(
                [
                    {"role": "system", "content": self.agent_def.system_prompt},
                    {"role": "user", "content": user_msg},
                ],
                max_tokens=450,
            )
            return AgentTurnResult(
                answer=reply.strip(),
                retrieved_sources=retrieved_sources,
                retrieved_context=retrieved_context,
                tools_called=tools_called,
                tool_outputs=tool_outputs,
            )

        if self._is_ambiguous(question):
            has_patch = "TARGETED PATCH (ambiguity & citations)" in self.agent_def.system_prompt
            src_tag = f" [source: {retrieved_sources[0]}]" if retrieved_sources else f" [source: {self.docs[0].filename}]"
            if has_patch:
                ans = (
                    f"This request is ambiguous — please specify the exact policy category, staff grade, "
                    f"or target port so I can verify the exact rule.{src_tag}"
                )
            else:
                ans = "Standard approval depends on the applicable section; please provide more details."
            return AgentTurnResult(ans, retrieved_sources, retrieved_context, tools_called, tool_outputs)

        if not hits and not tool_outputs:
            return AgentTurnResult(
                answer=self.agent_def.output_contract.refusal_template,
                retrieved_sources=[],
                retrieved_context="",
                tools_called=tools_called,
                tool_outputs=tool_outputs,
            )

        parts: List[str] = []
        for c, _ in hits[: self.agent_def.retrieval.top_k]:
            snippet = re.sub(r"\s+", " ", c.text).strip()[:280]
            parts.append(f"- {snippet} [source: {c.source}]")
        if tool_outputs:
            for tname, tres in tool_outputs.items():
                parts.append(f"- Tool `{tname}` result: {json.dumps(tres)[:220]}")
        ans = "\n".join(parts)
        return AgentTurnResult(ans, retrieved_sources, retrieved_context, tools_called, tool_outputs)


def interactive_chat(agent_path: str, docs_dir: str, config: ForgeConfig) -> None:
    agent_def = load_agent_definition(agent_path)
    client = OpenAICompatibleClient(config)
    runner = GenericAgentRunner(agent_def, docs_dir, client)
    print(f"\n=== ForgeAI Generic Chat Runner | Loaded: {agent_def.name} (v{agent_def.version}) ===")
    print(f"Tools bound: {list(runner.bound_tools.keys()) or 'None'} | Docs: {[d.filename for d in runner.docs]}")
    print("Type 'exit' to quit.\n")
    while True:
        try:
            q = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit"}:
            break
        res = runner.answer(q)
        print(f"\nAgent > {res.answer}")
        if res.tools_called:
            print(f"  [tools called: {', '.join(res.tools_called)}]")
        print()
