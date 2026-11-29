Markdown
# ForgeAI

**Author:** Harsh Vardhan Singh  
**Live App:** https://forgeai-oceanai-assignment.streamlit.app/  
**Demo Video:** https://drive.google.com/file/d/1dahNT0Eav_enxzX9tdecIKjXAJWgIJRj/view?usp=sharing  

ForgeAI is an automated agent builder created for the OceanAI Junior GenAI Engineer assignment. You give it a one-paragraph brief and a folder of domain documents, and it handles the rest: checking if the docs actually cover the brief, generating an agent config (`agent_definition.yaml`), writing a 24-case eval suite, running a separate judge model, and iterating on the prompt and retrieval settings until the score stops improving.

---

## How It Works

The pipeline lives under `forgeai/pipeline/` and runs in sequence:

1. **Intake & Groundability Guard:** Parses the brief and checks whether the supplied documents actually contain the domain terms needed to answer it.
2. **Agent Generation & Prompt Tournament:** Generates the agent definition, attaches only the tools the brief actually requires, and benchmarks multiple candidate system prompts before picking the winner.
3. **Eval Generation & Separate Judging:** Builds a 24-case test set (including edge cases and out-of-scope queries). To avoid self-evaluation bias, I configured Groq to run `openai/gpt-oss-20b` for the agent and `openai/gpt-oss-120b` as the judge.
4. **Targeted Optimization:** Reads the failure breakdown (e.g., hallucinations, missed citations) and adjusts retrieval parameters (`top_k`, `min_score`) or prompt guardrails across iterations, stopping early if gains plateau.
5. **Honest Quality Report:** Outputs `quality_report.md` alongside the raw JSON/YAML artifacts. Instead of weakening the judge to force a 100% score, remaining failures are kept in the report with a diagnosis of why they failed.

---

## Included Demos

Both end-to-end runs and their 6 generated artifacts (`requirements.json`, `agent_definition.yaml`, `eval_set.json`, `iteration_logs.json`, `scorecard.json`, `quality_report.md`) are committed under `artifacts/`:

- **`demo1_crew_leave` (Maritime Crew Leave & Repatriation):** Built from a CBA and shore-rotation handbook. Strict tool attachment only enabled `current_date` since leave eligibility depends on today's date and nothing else.
- **`demo2_bunker_procurement` (Bunker Fuel Procurement):** Built from bunkering SOPs. ForgeAI automatically attached `csv_lookup`, `calculator`, and `open_meteo_weather` without pulling in unrelated tools.

---

## Real Hurdles & Engineering Notes

A few practical issues I ran into and fixed along the way:

- **Groq Rate Limits (`429`) & Cloudflare Blocks (`403`):** Running a full 24-case eval loop plus optimization hits free-tier rate limits quickly. I added retry/backoff handling for `429` responses and custom `User-Agent` headers to avoid Cloudflare `403` rejections.
- **Offline Deterministic Mode (`--mock`):** Added a mock mode so the entire pipeline and Streamlit UI can be tested or demoed instantaneously without burning API quota.
- **Packaging for Streamlit Cloud:** Because the repo has a flat layout (`forgeai/`, `ui/`, `demos/`, `artifacts/`), `setuptools` initially rejected editable installs. I explicitly scoped `pyproject.toml` to `forgeai*` and added `-e .` to `requirements.txt` so `ui/app.py` resolves imports cleanly on Streamlit Community Cloud.
- **Why scores aren't 100%:** The few remaining failures in the reports are mostly sparse multi-document cross-references where lightweight TF-IDF/hybrid retrieval drops recall. Adding dense embeddings or a cross-encoder reranker would push those higher, which is noted in the reports.

---

## Stretch Goals Implemented

- **Prompt Tournament:** Benchmarks candidate system prompts on a calibration pass before locking in the best one.
- **Budget Enforcement:** Tracks token/time budgets across optimization loops.
- **Human-in-the-Loop Checkpoint:** Supports interactive confirmation or `--unattended` mode for automated evaluation.
- **Regression Testing:** Verifies that optimization fixes don't break previously passing cases.
- **Web UI (`ui/app.py`):** Two-tab Streamlit app for running the factory and chatting with any generated `agent_definition.yaml`.

---

## Local Setup & Usage

```bash
git clone [https://github.com/H4513/forgeai-oceanai.git](https://github.com/H4513/forgeai-oceanai.git)
cd forgeai-oceanai

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
Run the Factory (CLI)
Set your API key (Groq or any OpenAI-compatible endpoint):

Bash
export FORGEAI_API_KEY="your_key_here"
# Windows PowerShell: $env:FORGEAI_API_KEY="your_key_here"
Run unattended on any brief and document folder:

Bash
forgeai run --brief "demos/demo1_crew_leave/brief.txt" --docs "demos/demo1_crew_leave/docs" --out "artifacts/test_run" --unattended
(Add --mock to test offline without an API key.)

Chat with a Generated Agent
Bash
forgeai chat --agent "artifacts/demo1_crew_leave/agent_definition.yaml" --docs "demos/demo1_crew_leave/docs"
Launch the Streamlit UI
Bash
streamlit run ui/app.py
Repository Layout
forgeai/ — Core package (cli.py, config.py, ingest.py, runner.py, schemas.py, pipeline/, prompts/, tools/)

demos/ — Sample briefs and source PDFs for Demo 1 and Demo 2

artifacts/ — Generated configs, eval sets, scorecards, and quality reports

ui/ — Streamlit web interface (app.py)

tests/ — Unit tests (test_forgeai.py)
