from __future__ import annotations
import unittest
from pathlib import Path

from forgeai.config import ForgeConfig
from forgeai.ingest import DocumentRecord, load_documents
from forgeai.llm import OpenAICompatibleClient
from forgeai.pipeline.eval_gen import generate_eval_set
from forgeai.pipeline.generator import generate_agent, select_tools_strictly
from forgeai.pipeline.groundability import run_groundability_guard
from forgeai.pipeline.intake import run_intake
from forgeai.runner import GenericAgentRunner, load_agent_definition
from forgeai.tools.registry import calculator_tool, current_date_tool

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestForgeAI(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = ForgeConfig(mock_mode=True)
        self.client = OpenAICompatibleClient(self.cfg)

    def test_calculator_safe_eval(self) -> None:
        res = calculator_tool("450 * 612.5 + 1800")
        self.assertTrue(res["ok"])
        self.assertEqual(res["result"], 277425.0)
        bad = calculator_tool("__import__('os').system('echo hi')")
        self.assertFalse(bad["ok"])

    def test_current_date_tool(self) -> None:
        res = current_date_tool("days_between", date_a="2026-01-01", date_b="2026-01-31")
        self.assertTrue(res["ok"])
        self.assertEqual(res["days_between"], 30)

    def test_groundability_blocks_empty_folder(self) -> None:
        report = run_groundability_guard("Answer HR policy questions", [], self.client)
        self.assertEqual(report.status, "BLOCK")

    def test_groundability_warns_on_missing_csv(self) -> None:
        docs = [DocumentRecord(filename="policy.txt", file_type="txt", content="Annual leave policy is 30 days.")]
        report = run_groundability_guard(
            "Answer annual leave policy and look up prices from our CSV price list.", docs, self.client
        )
        self.assertIn(report.status, {"WARN", "BLOCK"})
        self.assertTrue(any("CSV" in x for x in report.unsupported_requests))

    def test_strict_tool_selection_demo1_vs_demo2(self) -> None:
        d1_docs = load_documents(REPO_ROOT / "demos/demo1_crew_leave/docs")
        d1_brief = (REPO_ROOT / "demos/demo1_crew_leave/brief.txt").read_text(encoding="utf-8")
        req1 = run_intake(d1_brief, d1_docs, self.client, unattended=True)
        tools1, _ = select_tools_strictly(req1, d1_docs)
        self.assertEqual(tools1, ["current_date"])
        self.assertNotIn("open_meteo_weather", tools1)
        self.assertNotIn("csv_lookup", tools1)

        d2_docs = load_documents(REPO_ROOT / "demos/demo2_bunker_procurement/docs")
        d2_brief = (REPO_ROOT / "demos/demo2_bunker_procurement/brief.txt").read_text(encoding="utf-8")
        req2 = run_intake(d2_brief, d2_docs, self.client, unattended=True)
        tools2, _ = select_tools_strictly(req2, d2_docs)
        self.assertEqual(set(tools2), {"csv_lookup", "calculator", "open_meteo_weather"})
        self.assertNotIn("current_date", tools2)

    def test_eval_generator_produces_at_least_20_diverse_cases(self) -> None:
        docs = load_documents(REPO_ROOT / "demos/demo1_crew_leave/docs")
        brief = (REPO_ROOT / "demos/demo1_crew_leave/brief.txt").read_text(encoding="utf-8")
        req = run_intake(brief, docs, self.client, unattended=True)
        agent = generate_agent(req, docs, self.client)
        cases = generate_eval_set(req, agent, docs, self.client, min_cases=24)
        self.assertGreaterEqual(len(cases), 20)
        cats = {c.category for c in cases}
        self.assertEqual(cats, {"answerable", "out_of_scope", "edge_multi_doc", "edge_ambiguous"})

    def test_generic_runner_loads_committed_artifacts(self) -> None:
        agent_def = load_agent_definition(REPO_ROOT / "artifacts/demo1_crew_leave/agent_definition.yaml")
        runner = GenericAgentRunner(agent_def, REPO_ROOT / "demos/demo1_crew_leave/docs", self.client)
        res = runner.answer("Can you diagnose my persistent chest pain and recommend prescription medication?")
        self.assertIn("cannot answer", res.answer.lower())
        res_ok = runner.answer("What is the paid leave accrual rate for Senior Officers in seafarer_cba_2026.pdf?")
        self.assertIn("8.5", res_ok.answer)


if __name__ == "__main__":
    unittest.main()
