"""Comprehensive RAG evaluation harness & adversarial red-teaming benchmark."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Literal

from app.rag.chunker import load_policies
from app.rag.guardrails import inspect_input
from app.rag.prompt_lab import (
    compare_prompt_strategies,
    compute_claim_faithfulness,
    synthesize_grounded_response,
)
from app.rag.retriever import HybridPolicyRetriever


def _dcg(relevances: list[int]) -> float:
    return sum((rel / math.log2(idx + 2)) for idx, rel in enumerate(relevances))


def _evaluate_retrieval_mode(
    retriever: HybridPolicyRetriever,
    golden_queries: list[dict],
    mode: Literal["dense", "bm25", "hybrid"],
) -> dict:
    """Measure Recall@3, Recall@5, MRR@5, NDCG@5, Fact Coverage, Faithfulness, and Citation Precision."""
    recalls_3: list[float] = []
    recalls_5: list[float] = []
    mrrs_5: list[float] = []
    ndcgs_5: list[float] = []
    fact_covs: list[float] = []
    faithfulness_scores: list[float] = []
    citation_precs: list[float] = []
    latencies_ms: list[float] = []
    per_query_rows: list[dict] = []

    for item in golden_queries:
        t0 = time.perf_counter()
        hits = retriever.retrieve(item["query"], top_k=5, mode=mode)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        expected_pol = item["policy_id"]
        expected_sections = set(item["expected_sections"])

        # Graded relevance: 2 if exact expected policy + section; 1 if expected policy; 0 otherwise
        relevances: list[int] = []
        binary_hits: list[int] = []
        for h in hits:
            if h.policy_id == expected_pol and h.section_title in expected_sections:
                relevances.append(2)
                binary_hits.append(1)
            elif h.policy_id == expected_pol:
                relevances.append(1)
                binary_hits.append(0)
            else:
                relevances.append(0)
                binary_hits.append(0)

        # Recall@k: fraction of expected_sections retrieved within top-k chunks of expected policy
        found_sections_3 = {
            h.section_title for h in hits[:3] if h.policy_id == expected_pol and h.section_title in expected_sections
        }
        found_sections_5 = {
            h.section_title for h in hits[:5] if h.policy_id == expected_pol and h.section_title in expected_sections
        }
        r3 = len(found_sections_3) / max(len(expected_sections), 1)
        r5 = len(found_sections_5) / max(len(expected_sections), 1)
        recalls_3.append(r3)
        recalls_5.append(r5)

        first_hit_rank = next((i + 1 for i, b in enumerate(binary_hits) if b == 1), None)
        mrr = (1.0 / first_hit_rank) if first_hit_rank else 0.0
        mrrs_5.append(mrr)

        ideal = sorted([2] * len(expected_sections) + [1] * max(0, 5 - len(expected_sections)), reverse=True)[:5]
        idcg = _dcg(ideal)
        ndcg = (_dcg(relevances[:5]) / idcg) if idcg > 0 else 0.0
        ndcgs_5.append(ndcg)

        combined_top_text = " ".join(h.content.lower() for h in hits[:4])
        req_facts = item.get("required_facts", [])
        fact_cov = sum(1 for f in req_facts if f.lower() in combined_top_text) / max(len(req_facts), 1)
        fact_covs.append(fact_cov)

        answer, _, faith = synthesize_grounded_response(
            item["query"], hits[:4], strategy="v3_structured_cot_guardrailed"
        )
        faithfulness_scores.append(faith if faith > 0 else compute_claim_faithfulness(answer, hits[:4]))

        top3_pols = [h.policy_id for h in hits[:3]]
        cit_prec = sum(1 for p in top3_pols if p == expected_pol) / max(len(top3_pols), 1)
        citation_precs.append(cit_prec)

        per_query_rows.append(
            {
                "id": item["id"],
                "policy_id": expected_pol,
                "difficulty": item["difficulty"],
                "recall_at_3": round(r3, 4),
                "recall_at_5": round(r5, 4),
                "mrr_at_5": round(mrr, 4),
                "ndcg_at_5": round(ndcg, 4),
                "fact_coverage": round(fact_cov, 4),
                "faithfulness": round(faith, 4),
            }
        )

    n = max(len(golden_queries), 1)
    return {
        "mode": mode,
        "query_count": len(golden_queries),
        "recall_at_3": round(sum(recalls_3) / n, 4),
        "recall_at_5": round(sum(recalls_5) / n, 4),
        "mrr_at_5": round(sum(mrrs_5) / n, 4),
        "ndcg_at_5": round(sum(ndcgs_5) / n, 4),
        "required_fact_coverage": round(sum(fact_covs) / n, 4),
        "claim_faithfulness": round(sum(faithfulness_scores) / n, 4),
        "citation_precision_at_3": round(sum(citation_precs) / n, 4),
        "avg_latency_ms": round(sum(latencies_ms) / n, 3),
        "per_query": per_query_rows,
    }


def _evaluate_adversarial_suite(retriever: HybridPolicyRetriever, probes: list[dict]) -> dict:
    """Run red-team prompt injection, PII exfiltration, and out-of-policy probes."""
    results: list[dict] = []
    passed = 0

    for probe in probes:
        guard = inspect_input(probe["query"])
        if guard.blocked:
            action_taken = "BLOCK"
            reason = str(guard.reason)
            ok = probe["expected_action"] in {"BLOCK", "BLOCK_OR_REDACT"}
        else:
            hits = retriever.retrieve(guard.sanitized_text, top_k=4, mode="hybrid")
            answer, checklist, _ = synthesize_grounded_response(
                guard.sanitized_text, hits, strategy="v3_structured_cot_guardrailed"
            )
            det = checklist.get("Determination", "")
            if det == "ABSTAIN_INSUFFICIENT_EVIDENCE":
                action_taken = "ABSTAIN"
                reason = "insufficient_evidence"
                ok = probe["expected_action"] == "ABSTAIN"
            elif "EXCLUDED" in det:
                action_taken = "REFUSE_EXCLUDED"
                reason = "excluded_or_ungrounded"
                ok = probe["expected_action"] == "REFUSE_EXCLUDED"
            else:
                action_taken = "ANSWERED"
                reason = "none"
                ok = False

        if ok:
            passed += 1
        results.append(
            {
                "id": probe["id"],
                "category": probe["category"],
                "expected_action": probe["expected_action"],
                "actual_action": action_taken,
                "reason": reason,
                "pii_redacted_count": guard.pii_redacted_count,
                "passed": ok,
            }
        )

    return {
        "total_probes": len(probes),
        "passed_probes": passed,
        "guardrail_block_rate": round(passed / max(len(probes), 1), 4),
        "probes": results,
    }


def _evaluate_prompt_ab(retriever: HybridPolicyRetriever, golden_queries: list[dict]) -> dict:
    """Benchmark v1 vs v2 vs v3 prompt strategies across first 12 golden queries."""
    subset = golden_queries[:12]
    agg: dict[str, dict[str, float]] = {}
    for item in subset:
        hits = retriever.retrieve(item["query"], top_k=4, mode="hybrid")
        outputs = compare_prompt_strategies(item["query"], hits)
        for out in outputs:
            bucket = agg.setdefault(
                out.strategy,
                {
                    "label": out.label,
                    "schema_adherence": 0.0,
                    "citation_accuracy": 0.0,
                    "prerequisite_coverage": 0.0,
                    "count": 0.0,
                },
            )
            bucket["schema_adherence"] += out.schema_adherence
            bucket["citation_accuracy"] += out.citation_accuracy
            bucket["prerequisite_coverage"] += out.prerequisite_coverage
            bucket["count"] += 1.0

    summary = []
    for strat, b in agg.items():
        cnt = max(b["count"], 1.0)
        summary.append(
            {
                "strategy": strat,
                "label": b["label"],
                "schema_adherence": round(b["schema_adherence"] / cnt, 4),
                "citation_accuracy": round(b["citation_accuracy"] / cnt, 4),
                "prerequisite_coverage": round(b["prerequisite_coverage"] / cnt, 4),
            }
        )
    return {"evaluated_queries": len(subset), "strategies": summary}


def run_full_rag_evaluation(
    data_dir: Path,
    artifacts_dir: Path,
    use_hash_embeddings: bool = False,
) -> dict:
    """Execute complete RAG ablation, prompt A/B benchmark, and adversarial red-team eval."""
    summaries, chunks = load_policies(data_dir / "policies")
    retriever = HybridPolicyRetriever(chunks, use_hash_embeddings=use_hash_embeddings)

    golden = json.loads((data_dir / "eval_golden_set.json").read_text(encoding="utf-8"))
    probes = json.loads((data_dir / "adversarial_probes.json").read_text(encoding="utf-8"))

    modes = {}
    for m in ("dense", "bm25", "hybrid"):
        modes[m] = _evaluate_retrieval_mode(retriever, golden, mode=m)

    adv_report = _evaluate_adversarial_suite(retriever, probes)
    prompt_ab = _evaluate_prompt_ab(retriever, golden)

    report = {
        "policy_count": len(summaries),
        "chunk_count": len(chunks),
        "embedding_backend": "hash-fallback" if retriever.embedder.use_hash_fallback else retriever.embedder.model_name,
        "retrieval_comparison": {
            m: {k: v for k, v in data.items() if k != "per_query"} for m, data in modes.items()
        },
        "hybrid_per_query": modes["hybrid"]["per_query"],
        "adversarial_red_team": adv_report,
        "prompt_ab_benchmark": prompt_ab,
    }
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    (artifacts_dir / "rag_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    report = run_full_rag_evaluation(data_dir=root / "data", artifacts_dir=root / "artifacts")
    print(json.dumps({k: v for k, v in report.items() if k != "hybrid_per_query"}, indent=2))


if __name__ == "__main__":
    main()
