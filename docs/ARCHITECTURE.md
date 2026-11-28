# CareAuth RAG Studio — System Architecture

## 1. Real-World Problem & Clinical Motivation
Prior-authorization denials stall timely diagnostics and specialty therapies while imposing manual appeal work on clinical teams. CareAuth RAG Studio grounds every triage decision and appeal letter in verifiable payer policy sections while enforcing HIPAA PII/PHI redaction and adversarial prompt-injection defenses.

## 2. Pipeline Overview

```text
React + TypeScript Studio UI (:5184)
   └──► FastAPI REST Engine (:8104)
             ├──► Guardrails Firewall & PII Redactor (guardrails.py)
             ├──► Hybrid Retriever (FAISS IndexFlatIP + BM25Okapi + RRF + Metadata Boost)
             ├──► PEFT LoRA Clinical Denial Triage Classifier (all-MiniLM-L6-v2 + LoRA r=8)
             ├──► Multi-Turn Chatbot & Appeal Letter Synthesizer (chatbot.py + prompt_lab.py)
             └──► RAGAS-Style Evaluation & Red-Team Harness (eval/rag_eval.py)
```

## 3. Core Components
- **Section-Aware Chunker (`backend/app/rag/chunker.py`)**: Extracts YAML frontmatter (`policy_id`, `specialty`, `cpt_codes`, `appeal_window_days`) and H2 sections, indexing explicit prerequisites and exclusion clauses separately for structured verification.
- **Hybrid Retrieval (`backend/app/rag/retriever.py`)**: Encodes policy chunks via L2-normalized mean-pooled `sentence-transformers/all-MiniLM-L6-v2` embeddings in `faiss.IndexFlatIP`, pairs with `BM25Okapi` lexical scoring, applies Reciprocal Rank Fusion (`k=60`), and boosts exact CPT/policy ID matches.
- **PEFT LoRA Fine-Tuning (`backend/app/ml/train_lora.py`)**: Attaches rank-8 LoRA adapters onto attention `query` and `value` projections using strictly split-isolated train/val/test clinical records (`verify_zero_leakage()`).
- **Prompt A/B Lab (`backend/app/rag/prompt_lab.py`)**: Compares `v1_zero_shot`, `v2_few_shot`, and `v3_structured_cot_guardrailed` strategies with sentence-level claim faithfulness checks and abstention thresholds.
