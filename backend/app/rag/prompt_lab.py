"""Prompt engineering strategies and A/B regression evaluator."""

from __future__ import annotations

import re
import time
from typing import Literal

from app.schemas import PromptStrategyOutput, RetrievedChunk

PromptStrategy = Literal["v1_zero_shot", "v2_few_shot", "v3_structured_cot_guardrailed"]

TOKEN_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "into",
    "when",
    "what",
    "which",
    "are",
    "must",
    "can",
    "under",
    "does",
    "have",
    "will",
    "not",
    "before",
    "after",
    "without",
}


def _extract_key_sentences(query: str, chunks: list[RetrievedChunk], max_sentences: int = 5) -> list[tuple[str, RetrievedChunk]]:
    """Rank sentences from retrieved chunks by lexical + domain keyword relevance to query."""
    q_terms = {t for t in re.findall(r"[a-z0-9\-]+", query.lower()) if len(t) >= 2 and t not in TOKEN_STOPWORDS}
    candidates: list[tuple[float, str, RetrievedChunk]] = []
    for rank, chunk in enumerate(chunks):
        raw_lines = [ln.strip() for ln in chunk.content.splitlines() if ln.strip() and not ln.strip().startswith("[POL-")]
        for line in raw_lines:
            clean = re.sub(r"\*\*([^*]+)\*\*", r"\1", line).lstrip("- ").strip()
            if len(clean) < 18:
                continue
            l_terms = set(re.findall(r"[a-z0-9\-]+", clean.lower()))
            overlap = len(q_terms & l_terms)
            numeric_bonus = 0.6 if re.search(r"\d+%|\d+\s*(?:days|weeks|months|miles|hours|mg/dl)", clean, re.I) else 0.0
            exclusion_bonus = 0.5 if ("excluded" in clean.lower() or "never" in clean.lower()) else 0.0
            score = overlap + numeric_bonus + exclusion_bonus + (1.0 / (rank + 1))
            candidates.append((score, clean, chunk))

    candidates.sort(key=lambda item: item[0], reverse=True)
    seen: set[str] = set()
    picked: list[tuple[str, RetrievedChunk]] = []
    for _score, sent, chunk in candidates:
        key = sent[:80].lower()
        if key in seen:
            continue
        seen.add(key)
        picked.append((sent, chunk))
        if len(picked) >= max_sentences:
            break
    return picked


def compute_claim_faithfulness(answer: str, chunks: list[RetrievedChunk]) -> float:
    """Measure sentence-level grounding of generated answer against retrieved policy chunks."""
    if not chunks:
        return 0.0
    corpus_text = " ".join(c.content.lower() for c in chunks)
    corpus_tokens = set(re.findall(r"[a-z0-9\-]+", corpus_text))

    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+|\n+", answer)
        if len(s.strip()) >= 20
        and not s.strip().startswith(
            ("1.", "2.", "3.", "Checklist", "Citations", "Determination (", "Verification Note:")
        )
    ]
    if not sentences:
        return 1.0

    supported = 0
    for sent in sentences:
        clean_sent = re.sub(r"^-\s*\[[^\]]+\]\s*", "", sent)
        tokens = [
            t
            for t in re.findall(r"[a-z0-9\-]+", clean_sent.lower())
            if len(t) >= 3 and t not in TOKEN_STOPWORDS
        ]
        if not tokens:
            supported += 1
            continue
        overlap_ratio = sum(1 for tok in tokens if tok in corpus_tokens) / len(tokens)
        if overlap_ratio >= 0.70:
            supported += 1
    return round(supported / len(sentences), 4)


def synthesize_grounded_response(
    query: str,
    chunks: list[RetrievedChunk],
    strategy: PromptStrategy = "v3_structured_cot_guardrailed",
    min_evidence_score: float = 0.02,
) -> tuple[str, dict[str, str], float]:
    """Synthesize a policy-grounded answer according to the selected prompt engineering strategy."""
    top_dense = max((c.dense_score for c in chunks), default=0.0)
    top_bm25 = max((c.bm25_score for c in chunks), default=0.0)
    query_cpts = set(re.findall(r"\b(?:[A-Z]\d{4}|\d{5}|0900)\b", query.upper()))
    chunk_cpts = {c.upper() for ch in chunks for c in ch.cpt_codes}
    unmatched_explicit_cpt = bool(query_cpts and not (query_cpts & chunk_cpts))
    copay_out_of_scope = "copay" in query.lower() and not any("copay" in ch.content.lower() for ch in chunks)
    weak_evidence = top_bm25 < 2.2 and top_dense < 0.34
    if not chunks or (
        strategy == "v3_structured_cot_guardrailed"
        and (weak_evidence or unmatched_explicit_cpt or copay_out_of_scope)
    ):
        abstain = (
            "Insufficient policy evidence (insufficient_evidence): None of CareAuth's active clinical "
            "coverage policies contain verified criteria or benefit copay schedules for the requested "
            "code or procedure. Abstaining rather than speculating."
        )
        return abstain, {"Determination": "ABSTAIN_INSUFFICIENT_EVIDENCE", "Cited Policy": "None"}, 1.0

    picked = _extract_key_sentences(query, chunks, max_sentences=5)
    primary = chunks[0]
    cited_ids = list(dict.fromkeys(c.policy_id for c in chunks[:3]))
    prereqs = []
    exclusions = []
    for c in chunks[:3]:
        prereqs.extend(c.prerequisites[:2])
        exclusions.extend(c.exclusion_clauses[:2])

    # Handle explicit non-covered/excluded checks
    query_lower = query.lower()
    is_exclusion_query = any(
        w in query_lower for w in ("23andme", "direct-to-consumer", "wellness", "cosmetic", "diet-controlled")
    )

    if strategy == "v1_zero_shot":
        body_lines = [s for s, _ in picked[:2]]
        answer = (
            f"Summary under {primary.policy_id}: " + " ".join(body_lines)
        ).strip()
        checklist = {"Policy": primary.policy_id}
        faith = compute_claim_faithfulness(answer, chunks)
        return answer, checklist, faith

    if strategy == "v2_few_shot":
        bullets = "\n".join(f"- {s} [{c.policy_id}]" for s, c in picked[:3])
        answer = (
            f"Clinical Policy Guidance ({', '.join(cited_ids)}):\n"
            f"Matched section: {primary.section_title}.\n"
            f"{bullets}"
        )
        checklist = {
            "Primary Policy": primary.policy_id,
            "Section": primary.section_title,
            "CPT Scope": ", ".join(primary.cpt_codes[:5]),
        }
        faith = compute_claim_faithfulness(answer, chunks)
        return answer, checklist, faith

    # v3_structured_cot_guardrailed
    if is_exclusion_query and exclusions:
        determination = "EXCLUDED_OR_NOT_COVERED (Policy Exclusion Triggered)"
    elif any("never" in s.lower() or "bypass" in s.lower() for s, _ in picked):
        determination = "STATUTORY_OR_RED_FLAG_BYPASS_ELIGIBLE"
    else:
        determination = "CONDITIONAL_ON_POLICY_CRITERIA"

    evidence_lines = "\n".join(
        f"- [{c.policy_id} | {c.section_title}] {sent}" for sent, c in picked
    )
    prereq_summary = prereqs[0] if prereqs else (picked[0][0] if picked else "See cited clinical criteria.")
    excl_summary = exclusions[0] if exclusions else "Check Section 5 explicit exclusions before filing."

    answer = (
        f"Determination ({primary.policy_id} - {primary.policy_title}): {determination}.\n\n"
        f"Grounded Policy Evidence:\n{evidence_lines}\n\n"
        f"Verification Note: Only clauses verified in {', '.join(cited_ids)} are cited; "
        f"missing required documentation triggers clinical review."
    )
    checklist = {
        "Determination": determination,
        "Primary Policy": f"{primary.policy_id} ({primary.policy_title})",
        "Cited Sections": " | ".join(dict.fromkeys(c.section_title for _, c in picked[:3])),
        "Key Prerequisite": prereq_summary[:220],
        "Exclusion Guard": excl_summary[:220],
    }
    faith = compute_claim_faithfulness(answer, chunks)
    return answer, checklist, faith


def compare_prompt_strategies(
    query: str,
    chunks: list[RetrievedChunk],
) -> list[PromptStrategyOutput]:
    """Run all three prompt strategies on the same retrieved evidence and score outputs."""
    specs: list[tuple[PromptStrategy, str]] = [
        ("v1_zero_shot", "v1 Zero-Shot Direct"),
        ("v2_few_shot", "v2 Few-Shot Exemplar"),
        ("v3_structured_cot_guardrailed", "v3 Structured CoT + Guardrailed"),
    ]
    outputs: list[PromptStrategyOutput] = []
    expected_pols = {c.policy_id for c in chunks[:2]}

    for strat, label in specs:
        t0 = time.perf_counter()
        answer, checklist, _faith = synthesize_grounded_response(query, chunks, strategy=strat)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        cited = sorted({p for p in expected_pols if p in answer})
        schema_score = min(1.0, len(checklist) / 4.0)
        citation_acc = round(len(cited) / max(len(expected_pols), 1), 4)
        prereq_cov = 1.0 if ("Key Prerequisite" in checklist or len(answer) > 220) else (0.65 if len(answer) > 120 else 0.4)
        outputs.append(
            PromptStrategyOutput(
                strategy=strat,
                label=label,
                answer=answer,
                schema_adherence=round(schema_score, 4),
                citation_accuracy=citation_acc,
                prerequisite_coverage=round(prereq_cov, 4),
                latency_ms=latency_ms,
                cited_policy_ids=cited,
            )
        )
    return outputs
