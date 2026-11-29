from __future__ import annotations
import argparse
import json
from pathlib import Path

from forgeai.config import ForgeConfig
from forgeai.ingest import load_documents
from forgeai.llm import OpenAICompatibleClient
from forgeai.pipeline.eval_gen import generate_eval_set
from forgeai.pipeline.generator import generate_agent
from forgeai.pipeline.intake import run_intake
from forgeai.pipeline.optimizer import run_critic_optimizer_loop
from forgeai.pipeline.regression import run_regression_check
from forgeai.pipeline.reporter import build_honest_report
from forgeai.runner import interactive_chat, save_agent_definition


def run_factory(
    brief: str,
    docs_dir: str,
    out_dir: str,
    config: ForgeConfig,
    unattended: bool = True,
    human_checkpoint: bool = False,
    tournament: bool = True,
) -> dict:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    docs = load_documents(docs_dir)
    client = OpenAICompatibleClient(config)

    requirements = run_intake(
        brief=brief,
        docs=docs,
        client=client,
        unattended=unattended,
        human_checkpoint=human_checkpoint,
    )
    (out_path / "requirements.json").write_text(requirements.model_dump_json(indent=2), encoding="utf-8")

    if requirements.groundability.status == "BLOCK":
        raise SystemExit(
            f"[ForgeAI BLOCKED] Groundability guard rejected this brief: {requirements.groundability.rationale}"
        )

    initial_agent = generate_agent(requirements, docs, client, run_tournament=tournament)

    eval_cases = generate_eval_set(requirements, initial_agent, docs, client, min_cases=24)
    (out_path / "eval_set.json").write_text(
        json.dumps([c.model_dump() for c in eval_cases], indent=2), encoding="utf-8"
    )

    final_agent, final_scores, logs, stopped_reason = run_critic_optimizer_loop(
        initial_agent=initial_agent,
        eval_cases=eval_cases,
        docs_dir=docs_dir,
        docs=docs,
        client=client,
    )

    save_agent_definition(final_agent, out_path / "agent_definition.yaml")
    (out_path / "iteration_logs.json").write_text(
        json.dumps([l.model_dump() for l in logs], indent=2), encoding="utf-8"
    )

    scorecard, report_md = build_honest_report(
        requirements=requirements,
        agent_def=final_agent,
        final_scores=final_scores,
        iteration_logs=logs,
        stopped_reason=stopped_reason,
        client=client,
    )
    (out_path / "scorecard.json").write_text(scorecard.model_dump_json(indent=2), encoding="utf-8")
    (out_path / "quality_report.md").write_text(report_md, encoding="utf-8")

    return {
        "agent_name": final_agent.name,
        "tools": final_agent.tools,
        "initial_pass_rate": scorecard.initial_pass_rate,
        "final_pass_rate": scorecard.final_pass_rate,
        "passed": scorecard.passed_cases,
        "total": scorecard.total_cases,
        "out_dir": str(out_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="forgeai", description="ForgeAI — Autonomous Agent Factory")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run ForgeAI end-to-end on a brief + document folder")
    p_run.add_argument("--brief", required=True, help="One-paragraph brief (or path to a .txt file)")
    p_run.add_argument("--docs", required=True, help="Path to folder containing PDF/CSV/TXT/MD files")
    p_run.add_argument("--out", required=True, help="Output directory for generated artifacts")
    p_run.add_argument("--base-url", default=None)
    p_run.add_argument("--api-key", default=None)
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--judge-model", default=None)
    p_run.add_argument("--unattended", action="store_true", help="Run without interactive prompts")
    p_run.add_argument("--human-checkpoint", action="store_true", help="Pause for human approval of requirements")
    p_run.add_argument("--mock", action="store_true", help="Run deterministic offline mode")

    p_chat = sub.add_parser("chat", help="Launch generic CLI chat runner for any generated agent")
    p_chat.add_argument("--agent", required=True, help="Path to agent_definition.yaml")
    p_chat.add_argument("--docs", required=True, help="Path to document folder")
    p_chat.add_argument("--model", default=None)
    p_chat.add_argument("--mock", action="store_true")

    p_reg = sub.add_parser("regress", help="Re-run existing eval set when documents change")
    p_reg.add_argument("--agent", required=True)
    p_reg.add_argument("--evals", required=True)
    p_reg.add_argument("--old-scorecard", required=True)
    p_reg.add_argument("--new-docs", required=True)
    p_reg.add_argument("--mock", action="store_true")

    args = parser.parse_args()
    cfg = ForgeConfig(mock_mode=getattr(args, "mock", False))
    if getattr(args, "base_url", None):
        cfg.base_url = args.base_url
    if getattr(args, "api_key", None):
        cfg.api_key = args.api_key
    if getattr(args, "model", None):
        cfg.model = args.model
    if getattr(args, "judge_model", None):
        cfg.judge_model = args.judge_model

    if args.cmd == "run":
        brief_text = Path(args.brief).read_text(encoding="utf-8").strip() if Path(args.brief).is_file() else args.brief
        res = run_factory(
            brief=brief_text,
            docs_dir=args.docs,
            out_dir=args.out,
            config=cfg,
            unattended=args.unattended,
            human_checkpoint=args.human_checkpoint,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "chat":
        interactive_chat(args.agent, args.docs, cfg)
    elif args.cmd == "regress":
        res = run_regression_check(args.agent, args.evals, args.old_scorecard, args.new_docs, cfg)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
