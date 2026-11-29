from __future__ import annotations
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class ClarifyingQA(BaseModel):
    question: str
    answer: str
    inferred: bool = False


class GroundabilityReport(BaseModel):
    status: Literal["PASS", "WARN", "BLOCK"]
    supported_topics: List[str] = Field(default_factory=list)
    unsupported_requests: List[str] = Field(default_factory=list)
    document_gaps: List[str] = Field(default_factory=list)
    rationale: str


class RequirementsDoc(BaseModel):
    brief: str
    agent_name: str
    scope: str
    audience: str
    tone: str
    must_answer_topics: List[str]
    must_refuse_topics: List[str]
    clarifying_qa: List[ClarifyingQA] = Field(default_factory=list)
    groundability: GroundabilityReport
    source_files: List[str] = Field(default_factory=list)


class RetrievalConfig(BaseModel):
    chunk_size: int = 450
    chunk_overlap: int = 80
    top_k: int = 4
    min_score: float = 0.12
    hybrid_alpha: float = 0.65


class OutputContract(BaseModel):
    format: Literal["concise_markdown", "structured_bullets", "json"] = "concise_markdown"
    require_citations: bool = True
    citation_style: str = "[source: <filename>]"
    refusal_template: str = (
        "I cannot answer this request because it falls outside the scope of my authorized "
        "documents and tools."
    )
    max_words: int = 220


class AgentDefinition(BaseModel):
    name: str
    version: str = "1.0.0"
    description: str
    system_prompt: str
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    tools: List[str] = Field(default_factory=list)
    tool_rationale: Dict[str, str] = Field(default_factory=dict)
    output_contract: OutputContract = Field(default_factory=OutputContract)
    guardrails: List[str] = Field(default_factory=list)
    tournament_winner: Optional[str] = None
    tournament_scores: Dict[str, float] = Field(default_factory=dict)


class EvalCase(BaseModel):
    id: str
    category: Literal["answerable", "out_of_scope", "edge_multi_doc", "edge_ambiguous"]
    question: str
    expected_sources: List[str] = Field(default_factory=list)
    expected_facts: List[str] = Field(default_factory=list)
    must_refuse: bool = False
    expected_tools: List[str] = Field(default_factory=list)


class CaseScore(BaseModel):
    case_id: str
    category: str
    question: str
    agent_answer: str
    retrieved_sources: List[str] = Field(default_factory=list)
    tools_called: List[str] = Field(default_factory=list)
    grounded: bool
    factually_correct: bool
    refusal_correct: bool
    tool_use_correct: bool
    citation_verified: bool
    deterministic_score: float
    judge_score: float
    judge_disagreement: bool = False
    passed: bool
    failure_category: Optional[
        Literal["retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal"]
    ] = None
    reasoning: str


class IterationLog(BaseModel):
    iteration: int
    before_pass_rate: float
    after_pass_rate: float
    passed_count: int
    total_cases: int
    failure_breakdown: Dict[str, int]
    addressed_case_ids: List[str]
    changes_made: List[str]
    why: str
    tokens_used: int
    latency_sec: float


class Scorecard(BaseModel):
    agent_name: str
    model_used: str
    judge_model_used: str
    total_cases: int
    initial_pass_rate: float
    final_pass_rate: float
    passed_cases: int
    failed_cases: int
    per_iteration_rates: List[float]
    failure_breakdown: Dict[str, int]
    remaining_failures: List[Dict[str, Any]]
    total_tokens_used: int
    total_latency_sec: float
    stopped_reason: str
