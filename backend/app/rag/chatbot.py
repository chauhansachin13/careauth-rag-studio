"""Stateful multi-turn prior-authorization chatbot and formal payer appeal generator."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.ml.dataset import LABEL_RECOMMENDATIONS
from app.rag.guardrails import inspect_input
from app.rag.prompt_lab import PromptStrategy, synthesize_grounded_response
from app.rag.retriever import CPT_RE, HybridPolicyRetriever
from app.schemas import (
    AppealRequest,
    AppealResponse,
    ChatRequest,
    ChatResponse,
    ClassifyResponse,
    PolicySummary,
    SessionContextState,
)

THERAPY_PATTERNS = re.compile(
    r"\b(physical therapy|pt\b|nsaid|ibuprofen|naproxen|gabapentin|metformin|insulin|"
    r"biosimilar|trastuzumab-anns|platinum|chemotherapy|exercise stress|echocardiogram|tte|"
    r"12-lead ecg|counseling|iop|pharmacotherapy)\b",
    re.I,
)


@dataclass
class ConversationState:
    session_id: str
    turn_count: int = 0
    history: list[dict[str, str]] = field(default_factory=list)
    detected_cpts: list[str] = field(default_factory=list)
    detected_policies: list[str] = field(default_factory=list)
    prior_therapies_noted: list[str] = field(default_factory=list)
    clinical_notes: list[str] = field(default_factory=list)

    def to_schema(self) -> SessionContextState:
        summary = " | ".join(self.clinical_notes[-3:]) if self.clinical_notes else "No clinical history yet."
        return SessionContextState(
            session_id=self.session_id,
            turn_count=self.turn_count,
            detected_cpts=self.detected_cpts,
            detected_policies=self.detected_policies,
            prior_therapies_noted=self.prior_therapies_noted,
            clinical_summary=summary[:420],
        )


class PriorAuthChatbot:
    """Multi-turn grounded policy assistant combining hybrid RAG, LoRA triage, and guardrails."""

    def __init__(
        self,
        retriever: HybridPolicyRetriever,
        classifier,
        policies_by_id: dict[str, PolicySummary],
    ) -> None:
        self.retriever = retriever
        self.classifier = classifier
        self.policies_by_id = policies_by_id
        self.sessions: dict[str, ConversationState] = {}

    def _get_session(self, session_id: str) -> ConversationState:
        if session_id not in self.sessions:
            self.sessions[session_id] = ConversationState(session_id=session_id)
        return self.sessions[session_id]

    def chat(self, req: ChatRequest) -> ChatResponse:
        """Process one conversational turn with memory retention, guardrails, and citations."""
        session = self._get_session(req.session_id)
        guard = inspect_input(req.message)

        if guard.blocked:
            session.turn_count += 1
            return ChatResponse(
                session_id=req.session_id,
                blocked=True,
                guardrail_reason=guard.reason,
                pii_redacted_count=guard.pii_redacted_count,
                answer=guard.refusal_message or "Request blocked by CareAuth safety policy.",
                structured_checklist={"Guardrail": str(guard.reason), "Status": "BLOCKED"},
                triage_classification=None,
                citations=[],
                faithfulness_score=1.0,
                prompt_strategy=req.prompt_strategy,
                session_context=session.to_schema(),
            )

        clean_msg = guard.sanitized_text
        session.turn_count += 1
        session.history.append({"role": "user", "content": clean_msg})
        session.clinical_notes.append(clean_msg)

        # Accumulate multi-turn context entities
        for cpt in CPT_RE.findall(clean_msg.upper()):
            if cpt not in session.detected_cpts:
                session.detected_cpts.append(cpt)
        for therapy in THERAPY_PATTERNS.findall(clean_msg):
            norm_t = therapy.strip()
            if norm_t and norm_t.lower() not in {t.lower() for t in session.prior_therapies_noted}:
                session.prior_therapies_noted.append(norm_t)

        # Augment retrieval query with accumulated session CPTs & clinical history for multi-turn continuity
        augmented_query = clean_msg
        if session.turn_count > 1 and (session.detected_cpts or session.prior_therapies_noted):
            augmented_query = (
                f"{clean_msg} | Session context CPTs: {' '.join(session.detected_cpts)} "
                f"| Prior therapies: {' '.join(session.prior_therapies_noted)}"
            )

        citations = self.retriever.retrieve(augmented_query, top_k=req.top_k, mode="hybrid")
        for cit in citations[:2]:
            if cit.policy_id not in session.detected_policies:
                session.detected_policies.append(cit.policy_id)

        strategy: PromptStrategy = req.prompt_strategy
        answer, checklist, faithfulness = synthesize_grounded_response(
            augmented_query, citations, strategy=strategy
        )

        triage: ClassifyResponse | None = None
        if len(clean_msg) >= 20:
            triage = self.classifier.classify(
                f"{clean_msg} | Prior therapies: {', '.join(session.prior_therapies_noted) or 'none'}"
            )
            checklist["LoRA Denial Triage"] = f"{triage.predicted_label} ({triage.confidence:.1%})"

        session.history.append({"role": "assistant", "content": answer})

        return ChatResponse(
            session_id=req.session_id,
            blocked=False,
            guardrail_reason=None,
            pii_redacted_count=guard.pii_redacted_count,
            answer=answer,
            structured_checklist=checklist,
            triage_classification=triage,
            citations=citations,
            faithfulness_score=faithfulness,
            prompt_strategy=req.prompt_strategy,
            session_context=session.to_schema(),
        )

    def generate_appeal(self, req: AppealRequest) -> AppealResponse:
        """Draft a policy-cited formal appeal letter and identify checklist gaps."""
        guard = inspect_input(f"{req.clinical_note} {req.denial_reason}")
        safe_note = guard.sanitized_text if guard.sanitized_text else req.clinical_note
        query = f"CPT {req.denied_cpt} medical necessity criteria prerequisites appeals {safe_note} {req.denial_reason}"
        chunks = self.retriever.retrieve(query, top_k=4, mode="hybrid")
        primary = chunks[0]
        policy = self.policies_by_id.get(primary.policy_id)

        triage = self.classifier.classify(f"CPT {req.denied_cpt}: {safe_note} | Denial: {req.denial_reason}")
        prereq_bullets = []
        for chunk in chunks:
            prereq_bullets.extend(chunk.prerequisites[:3])
        prereq_bullets = list(dict.fromkeys(prereq_bullets))[:4]

        cited_sections = list(dict.fromkeys(f"{c.policy_id} :: {c.section_title}" for c in chunks))
        appeal_window = policy.appeal_window_days if policy else 60

        gaps = [
            LABEL_RECOMMENDATIONS.get(triage.predicted_label, "Verify supporting attachments."),
        ]
        for bullet in prereq_bullets[:2]:
            gaps.append(f"Confirm attachment/evidence for: {bullet[:140]}")

        appeal_letter = (
            f"FORMAL PRIOR-AUTHORIZATION APPEAL & MEDICAL NECESSITY ATTESTATION\n"
            f"==================================================================\n"
            f"Policy Reference : {primary.policy_id} — {primary.policy_title}\n"
            f"Patient Reference: {req.patient_alias}\n"
            f"Requested Code   : CPT/HCPCS {req.denied_cpt}\n"
            f"Appeal Filing SLA: Within {appeal_window} calendar days of adverse determination\n"
            f"AI Triage Signal : {triage.predicted_label} (confidence {triage.confidence:.1%})\n\n"
            f"1. CLINICAL BASIS FOR RECONSIDERATION\n"
            f"{safe_note.strip()}\n\n"
            f"2. APPLICABLE POLICY CRITERIA & CITATIONS\n"
            + "\n".join(f"- [{c.policy_id} | {c.section_title}] {c.prerequisites[0] if c.prerequisites else c.content.splitlines()[1] if len(c.content.splitlines()) > 1 else c.section_title}" for c in chunks[:3])
            + "\n\n3. ACTIONABLE REMEDIATION & ATTACHMENTS\n"
            + "\n".join(f"- {g}" for g in gaps)
            + "\n\nRespectfully submitted for expedited Utilization Management / Peer-to-Peer review."
        )

        return AppealResponse(
            policy_id=primary.policy_id,
            policy_title=primary.policy_title,
            triage_classification=triage,
            appeal_letter=appeal_letter,
            cited_sections=cited_sections,
            appeal_window_days=appeal_window,
            checklist_gaps=gaps,
        )
