# ForgeAI — The Agent That Builds Agents

**OceanAI — Jr. GenAI Engineer Campus Recruitment Assignment**

ForgeAI is an autonomous agent factory that takes a one-paragraph brief and an unseen folder of documents (`.pdf`, `.csv`, `.txt`, `.md`), interviews the requester, verifies groundability, generates a declarative agent definition, auto-creates a 24-case grounded evaluation suite, runs a hybrid de-biased judge, applies targeted critic-optimizer patches (max 3 iterations), and ships a runnable agent with an honest quality report.

---

## Quickstart (Live Review — Unattended Run)

```bash
pip install -r requirements.txt
pip install -e .
```

### 1. Run with a Local Open Model (Ollama)
```bash
ollama pull llama3.1:8b
ollama pull gemma4:12b   # Optional separate judge model to eliminate self-preference bias

export FORGEAI_BASE_URL=http://localhost:11434/v1
export FORGEAI_API_KEY=ollama
export FORGEAI_MODEL=llama3.1:8b
export FORGEAI_JUDGE_MODEL=gemma4:12b

# Unattended factory run on any unseen brief + folder
forgeai run \
  --brief "Your one-paragraph brief here" \
  --docs /path/to/unseen_docs \
  --out artifacts/live_review \
  --unattended
```

### 2. Chat with Any Generated Agent (Generic Runner)
```bash
forgeai chat \
  --agent artifacts/live_review/agent_definition.yaml \
  --docs /path/to/unseen_docs
```

### 3. Launch the Streamlit Web UI (Stretch Goal)
```bash
streamlit run ui/app.py
```

### 4. Offline Smoke Test / Unit Tests (Zero API Keys Required)
```bash
python -m unittest discover -s tests -v
forgeai run --brief demos/demo1_crew_leave/brief.txt --docs demos/demo1_crew_leave/docs --out artifacts/test_run --unattended --mock
```

---

## Core Requirements Coverage (9/9) + Stretch Goals

| Requirement | Implementation | Key Design Choice |
| --- | --- | --- |
| **1. Intake Interviewer** | `forgeai/pipeline/intake.py` | Asks at most 5 clarifying questions (interactive CLI or `--unattended`), outputs `requirements.json` |
| **2. Groundability Guard** | `forgeai/pipeline/groundability.py` | Deterministic lexical/CSV coverage + LLM gap check (`PASS` / `WARN` / `BLOCK`) before generation |
| **3. Agent Generator** | `forgeai/pipeline/generator.py` | Emits declarative `agent_definition.yaml` with strict positive-clause tool attachment |
| **4. Eval Generator** | `forgeai/pipeline/eval_gen.py` | Auto-generates 24 cases from docs (12 answerable, 5 out-of-scope, 4 multi-doc/tool, 3 ambiguous); prompt committed in `forgeai/prompts/eval_generator.md` |
| **5. De-Biased Judge** | `forgeai/pipeline/judge.py` | Deterministic checks (citations, fact coverage, refusal, tool audit, word cap) + blind separate-model LLM judge + disagreement flagging |
| **6. Critic-Optimizer Loop** | `forgeai/pipeline/optimizer.py` | Classifies failures (`retrieval_miss`, `prompt_defect`, `hallucination`, `wrong_refusal`), applies targeted patches (max 3 iterations), rejects regressions, logs every diff in `iteration_logs.json` |
| **7. Honest Reporting** | `forgeai/pipeline/reporter.py` | Emits `scorecard.json` and `quality_report.md` detailing exact remaining failures and root causes |
| **8. Runnable Product** | `forgeai/runner.py` + `ui/app.py` | Generic CLI & Streamlit chat runner loading any `agent_definition.yaml` and binding only declared tools |
| **9. Two Full Demos** | `demos/` + `artifacts/` | Two contrasting maritime briefs with full committed artifacts and synthesis prompts |

### Implemented Stretch Goals
- **Prompt Tournament:** Proposes 3 candidate system prompts (`guardrail_first`, `structured_analytical`, `concise_operator`) and records tournament calibration scores in `quality_report.md`.
- **Budget Enforcement:** Enforces `FORGEAI_MAX_TOKENS`, `FORGEAI_MAX_LATENCY_SEC`, and early stopping on diminishing returns (`< 2%` gain).
- **Human Checkpoint:** `--human-checkpoint` flag pauses after requirements synthesis for requester review/edits.
- **Regression Mode:** `forgeai regress --agent ... --evals ... --old-scorecard ... --new-docs ...` reports newly broken and newly fixed cases when source documents change.
- **Web UI:** Streamlit 2-tab app (`ui/app.py`) for both ForgeAI Factory and Generic Chat Runner.

---

## Committed Demo Results

| Demo | Domain | Tools Attached (Strict Policy) | Pass Rate Trajectory | Stop Reason | Artifacts |
| --- | --- | --- | --- | --- | --- |
| **Demo 1** | Maritime Crew Leave & Shore-Rotation Auditor (2 PDFs) | `["current_date"]` only | **75.0% -> 95.8%** (23/24) | `diminishing_returns_early_stop` | `artifacts/demo1_crew_leave/` |
| **Demo 2** | Port Bunker Procurement & Weather Advisor (PDF + CSV) | `["csv_lookup", "calculator", "open_meteo_weather"]` | **70.8% -> 83.3%** (20/24; Iter 2 regression rejected) | `diminishing_returns_early_stop` | `artifacts/demo2_bunker_procurement/` |

Notice how Demo 2's critic-optimizer loop tried widening chunk size in Iteration 2, observed a regression (`83.3% -> 75.0%`), **automatically rejected the regressive patch**, preserved `v1.0.1` at `83.3%`, and honestly documented the 4 remaining multi-document retrieval misses in `artifacts/demo2_bunker_procurement/quality_report.md`.

---

## Repository Structure

```text
forgeai/
  cli.py                 # `forgeai run`, `forgeai chat`, `forgeai regress`
  config.py              # OpenAI-compatible model & budget config
  ingest.py              # PDF/CSV/TXT/MD loader + hybrid retriever
  llm.py                 # Zero-SDK OpenAI-compatible client + robust JSON extractor
  runner.py              # Generic agent runtime + CLI chat runner
  schemas.py             # Pydantic v2 schemas for all artifacts
  pipeline/              # intake, groundability, generator, eval_gen, judge, optimizer, reporter, regression
  tools/registry.py      # 4 tools: csv_lookup, calculator, open_meteo_weather, current_date
  prompts/               # All 6 committed stage prompts (.md)
ui/app.py                # Streamlit Web UI
tests/test_forgeai.py    # Unit test suite
demos/                   # 2 contrasting maritime datasets + briefs + SYNTHESIS_PROMPTS.md
artifacts/               # Full committed artifacts for both demo runs
```
