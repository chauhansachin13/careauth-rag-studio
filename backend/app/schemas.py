"""Pydantic request and response models for CareAuth RAG Studio."""

from typing import Literal

from pydantic import BaseModel, Field


class PolicyChunkSchema(BaseModel):
    """Structured section chunk extracted from a clinical policy document."""

    chunk_id: str
    policy_id: str
    policy_title: str
    specialty: str
    section_title: str
    cpt_codes: list[str]
    prerequisites: list[str]
    exclusion_clauses: list[str]
    content: str
    token_count: int


class RetrievedChunk(BaseModel):
    """Chunk returned by dense, sparse, or hybrid RRF retrieval."""

    chunk_id: str
    policy_id: str
    policy_title: str
    specialty: str
    section_title: str
    cpt_codes: list[str]
    prerequisites: list[str]
    exclusion_clauses: list[str]
    content: str
    rrf_score: float = 0.0
    dense_score: float = 0.0
    bm25_score: float = 0.0
    metadata_boost: float = 0.0
    dense_rank: int | None = None
    bm25_rank: int | None = None


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=12)
    mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    policy_filter: str | None = None


class RetrieveResponse(BaseModel):
    query: str
    mode: str
    results: list[RetrievedChunk]


class ClassifyRequest(BaseModel):
    clinical_text: str = Field(..., min_length=10, max_length=4000)


class ClassProbability(BaseModel):
    label: str
    probability: float


class ClassifyResponse(BaseModel):
    predicted_label: str
    confidence: float
    probabilities: list[ClassProbability]
    model_source: str
    recommended_action: str


class ChatRequest(BaseModel):
    session_id: str = Field(default="default-session", min_length=1, max_length=128)
    message: str = Field(..., min_length=2, max_length=4000)
    prompt_strategy: Literal[
        "v1_zero_shot", "v2_few_shot", "v3_structured_cot_guardrailed"
    ] = "v3_structured_cot_guardrailed"
    top_k: int = Field(default=4, ge=1, le=8)


class SessionContextState(BaseModel):
    session_id: str
    turn_count: int
    detected_cpts: list[str]
    detected_policies: list[str]
    prior_therapies_noted: list[str]
    clinical_summary: str


class ChatResponse(BaseModel):
    session_id: str
    blocked: bool
    guardrail_reason: str | None = None
    pii_redacted_count: int = 0
    answer: str
    structured_checklist: dict[str, str]
    triage_classification: ClassifyResponse | None = None
    citations: list[RetrievedChunk]
    faithfulness_score: float
    prompt_strategy: str
    session_context: SessionContextState


class AppealRequest(BaseModel):
    session_id: str | None = None
    patient_alias: str = Field(default="Member [REDACTED]", max_length=120)
    clinical_note: str = Field(..., min_length=15, max_length=4000)
    denied_cpt: str = Field(..., min_length=3, max_length=32)
    denial_reason: str = Field(default="", max_length=500)


class AppealResponse(BaseModel):
    policy_id: str
    policy_title: str
    triage_classification: ClassifyResponse
    appeal_letter: str
    cited_sections: list[str]
    appeal_window_days: int
    checklist_gaps: list[str]


class PromptCompareRequest(BaseModel):
    query: str = Field(..., min_length=5, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=8)


class PromptStrategyOutput(BaseModel):
    strategy: str
    label: str
    answer: str
    schema_adherence: float
    citation_accuracy: float
    prerequisite_coverage: float
    latency_ms: float
    cited_policy_ids: list[str]


class PromptCompareResponse(BaseModel):
    query: str
    retrieved_policies: list[str]
    strategies: list[PromptStrategyOutput]


class PolicySummary(BaseModel):
    policy_id: str
    title: str
    specialty: str
    effective_date: str
    cpt_codes: list[str]
    prior_auth_validity_days: int
    appeal_window_days: int
    chunk_count: int
    sections: list[str]
