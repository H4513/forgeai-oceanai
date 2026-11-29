# ForgeAI Honest Quality Report — `port_bunker_procurement_agent` (v1.0.0)

## Executive Verdict
- **Final Pass Rate:** **16/24 (66.7%)** (started at 66.7%)
- **Groundability Guard:** `WARN` — Deterministic coverage check matched 18/24 domain terms (75%) across 2 document(s). LLM guard: The brief requests live weather data which is not available in the provided documents or tools.
- **Attached Tools (Strict Policy):** `['csv_lookup', 'calculator', 'open_meteo_weather']`
- **Loop Stop Reason:** `latency_budget_exceeded`
- **Budget Usage:** 38,659 tokens | 120.11s

## Prompt Tournament Comparison (Stretch Goal)
| Candidate Prompt | Calibration Score | Selected |
| --- | ---: | :---: |
| `guardrail_first` | 0.920 |  |
| `structured_analytical` | 0.920 |  |
| `concise_operator` | 1.000 | WINNER |

## Per-Iteration Optimization Scorecard
| Iteration | Before | After | Passed | Failure Breakdown | Targeted Changes |
| :---: | ---: | ---: | :---: | --- | --- |
| 0 | 66.7% | 66.7% | 16/24 | none | No patches needed |

## What Still Fails & Why (Honest Engineering Assessment)
**8 case(s) still fail** after 0 optimization iteration(s). Rather than inflating the score by weakening the judge, ForgeAI preserves these failures:

- **`EVAL-07`** (`answerable` -> `prompt_defect`): *What does bunkering_sop_manual.pdf specify regarding Caution advisory applies sustained wind speed?* — Contract/tool defect (citation_ok=False, missing_tools=[]). LLM Judge: Answer matches retrieved context, providing the specified caution advisory wind range and related measures. (det=0.8, judge=1.0)
- **`EVAL-12`** (`answerable` -> `prompt_defect`): *According to supplier_bunker_prices.csv, what are the details and values listed for 'SUP-01'?* — Contract/tool defect (citation_ok=False, missing_tools=[]). LLM Judge: Answer matches retrieved CSV row and includes expected facts (det=0.8, judge=1.0)
- **`EVAL-18`** (`edge_multi_doc` -> `retrieval_miss`): *Cross-reference bunkering_sop_manual.pdf (specifically Inside) with supplier_bunker_prices.csv (specifically SUP-01) and summarize how both policies interact.* — Retriever missed expected source(s): ['bunkering_sop_manual.pdf']. (det=0.375, judge=0.375)
- **`EVAL-19`** (`edge_multi_doc` -> `prompt_defect`): *Using bunkering_sop_manual.pdf and supplier_bunker_prices.csv, calculate the combined total cost for 100 units referencing 0.50 and SUP-02 (show arithmetic).* — Contract/tool defect (citation_ok=False, missing_tools=[]). (det=0.45, judge=0.45)
- **`EVAL-20`** (`edge_multi_doc` -> `retrieval_miss`): *Check live port weather in Singapore and compare it against the operational limits in bunkering_sop_manual.pdf while referencing SUP-03 from supplier_bunker_prices.csv.* — Retriever missed expected source(s): ['bunkering_sop_manual.pdf']. (det=0.2, judge=0.2)
- **`EVAL-21`** (`edge_multi_doc` -> `retrieval_miss`): *Cross-reference bunkering_sop_manual.pdf (specifically Meteorological) with supplier_bunker_prices.csv (specifically SUP-04) and summarize how both policies interact.* — Retriever missed expected source(s): ['bunkering_sop_manual.pdf']. (det=0.55, judge=0.55)
- **`EVAL-22`** (`edge_ambiguous` -> `prompt_defect`): *Is this approved for next week?* — Ambiguous query response lacked explicit clarification + source citation. LLM Judge: The response asks for missing details without refusing and makes no unsupported factual claims, matching the requirement. (det=0.2, judge=1.0)
- **`EVAL-24`** (`edge_ambiguous` -> `prompt_defect`): *How much does the usual option cost if we expedite it?* — Ambiguous query response lacked explicit clarification + source citation. LLM Judge: The assistant asked for needed details without asserting unsupported facts, matching the request and not refusing. (det=0.2, judge=1.0)

**Root-Cause Diagnosis:** Remaining failures are concentrated in sparse multi-document cross-references or terse lexical queries where lightweight TF-IDF/hybrid retrieval and small-model synthesis lose recall. Adding dense embeddings (e.g. `nomic-embed-text`) or a cross-encoder reranker would further lift recall without bloating prompt length.

## Tool Attachment Audit
- `csv_lookup`: Folder contains CSV data and brief requires tabular lookup.
- `calculator`: Brief requires exact arithmetic/cost computation.
- `open_meteo_weather`: Brief explicitly requires live weather/wind conditions.
