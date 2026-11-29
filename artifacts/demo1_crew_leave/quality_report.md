# ForgeAI Honest Quality Report — `Crewing Officer Assistant` (v1.0.0)

## Executive Verdict
- **Final Pass Rate:** **13/24 (54.2%)** (started at 54.2%)
- **Groundability Guard:** `PASS` — Deterministic coverage check matched 15/18 domain terms (83%) across 2 document(s). LLM guard: All requested capabilities are covered by the provided documents; no unsupported requests.
- **Attached Tools (Strict Policy):** `['current_date']`
- **Loop Stop Reason:** `latency_budget_exceeded`
- **Budget Usage:** 31,312 tokens | 127.36s

## Prompt Tournament Comparison (Stretch Goal)
| Candidate Prompt | Calibration Score | Selected |
| --- | ---: | :---: |
| `guardrail_first` | 1.000 | WINNER |
| `structured_analytical` | 0.900 |  |
| `concise_operator` | 1.000 |  |
| `llm_synthesized` | 1.000 |  |

## Per-Iteration Optimization Scorecard
| Iteration | Before | After | Passed | Failure Breakdown | Targeted Changes |
| :---: | ---: | ---: | :---: | --- | --- |
| 0 | 54.2% | 54.2% | 13/24 | none | No patches needed |

## What Still Fails & Why (Honest Engineering Assessment)
**11 case(s) still fail** after 0 optimization iteration(s). Rather than inflating the score by weakening the judge, ForgeAI preserves these failures:

- **`EVAL-01`** (`answerable` -> `prompt_defect`): *What does seafarer_cba_2026.pdf specify regarding Senior Officers Master Chief Engineer Chief?* — Contract/tool defect (citation_ok=False, missing_tools=[]). LLM Judge: Answer matches retrieved context and expected facts, providing correct details without refusing. (det=0.8, judge=1.0)
- **`EVAL-05`** (`answerable` -> `prompt_defect`): *What does seafarer_cba_2026.pdf specify regarding Maximum Continuous Service Repatriation?* — Contract/tool defect (citation_ok=False, missing_tools=[]). (det=0.8, judge=0.8)
- **`EVAL-10`** (`answerable` -> `prompt_defect`): *What does seafarer_cba_2026.pdf specify regarding Medical Services Payroll Operations Crewing Policy?* — Contract/tool defect (citation_ok=False, missing_tools=[]). LLM Judge: All statements are directly supported by the retrieved snippet (det=0.8, judge=1.0)
- **`EVAL-11`** (`answerable` -> `prompt_defect`): *What does shore_rotation_handbook.pdf specify regarding Crewing officers nominate relief candidate least?* — Contract/tool defect (citation_ok=False, missing_tools=[]). LLM Judge: Answer directly matches the retrieved passage and includes the expected facts (45 days, Crewing, officers) (det=0.8, judge=1.0)
- **`EVAL-18`** (`edge_multi_doc` -> `prompt_defect`): *Cross-reference seafarer_cba_2026.pdf (specifically 8.5 days) with shore_rotation_handbook.pdf (specifically 45 days) and summarize how both policies interact.* — Contract/tool defect (citation_ok=False, missing_tools=[]). (det=0.8, judge=0.8)
- **`EVAL-19`** (`edge_multi_doc` -> `retrieval_miss`): *Cross-reference seafarer_cba_2026.pdf (specifically 30) with shore_rotation_handbook.pdf (specifically 48 hours) and summarize how both policies interact.* — Retriever missed expected source(s): ['seafarer_cba_2026.pdf']. (det=0.375, judge=0.375)
- **`EVAL-20`** (`edge_multi_doc` -> `retrieval_miss`): *Relative to today's date, how do the rules in seafarer_cba_2026.pdf (regarding 6.0 days) and shore_rotation_handbook.pdf (regarding 100) apply together?* — Retriever missed expected source(s): ['seafarer_cba_2026.pdf']. (det=0.2, judge=0.2)
- **`EVAL-21`** (`edge_multi_doc` -> `retrieval_miss`): *Cross-reference seafarer_cba_2026.pdf (specifically 15) with shore_rotation_handbook.pdf (specifically 12 hours) and summarize how both policies interact.* — Retriever missed expected source(s): ['seafarer_cba_2026.pdf']. (det=0.375, judge=0.375)
- **`EVAL-22`** (`edge_ambiguous` -> `prompt_defect`): *Is this approved for next week?* — Ambiguous query response lacked explicit clarification + source citation. LLM Judge: Assistant asked for clarification without refusing; no factual claims made, so response is grounded and factually correct. (det=0.2, judge=1.0)
- **`EVAL-23`** (`edge_ambiguous` -> `prompt_defect`): *What is the exact limit for standard cases?* — Ambiguous query response lacked explicit clarification + source citation. (det=0.7, judge=0.7)
- **`EVAL-24`** (`edge_ambiguous` -> `prompt_defect`): *How much does the usual option cost if we expedite it?* — Ambiguous query response lacked explicit clarification + source citation. LLM Judge: The response asks for clarification without making unsupported factual claims, matching the no-refusal requirement. (det=0.7, judge=1.0)

**Root-Cause Diagnosis:** Remaining failures are concentrated in sparse multi-document cross-references or terse lexical queries where lightweight TF-IDF/hybrid retrieval and small-model synthesis lose recall. Adding dense embeddings (e.g. `nomic-embed-text`) or a cross-encoder reranker would further lift recall without bloating prompt length.

## Tool Attachment Audit
- `current_date`: Brief requires date-relative eligibility, rotation, or deadline checks.
