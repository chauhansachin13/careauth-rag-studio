# CareAuth RAG Studio

**Clinical Prior-Authorization & Insurance Policy Intelligence — PEFT LoRA Fine-Tuned Transformer, Hybrid FAISS/BM25 RAG Chatbot, Prompt A/B Lab & Adversarial Evaluation Platform**

CareAuth RAG Studio solves a major healthcare operations bottleneck: **15–20% of valid prior-authorization & specialty care requests face initial denials** due to dense multi-section clinical policies, missing prerequisite diagnostics, and rigid step-therapy clauses. CareAuth pairs **domain-fine-tuned PEFT LoRA classification** with **citation-grounded Hybrid RAG**, **multi-turn clinical context memory**, **automated payer appeal letter synthesis**, **HIPAA PHI redaction**, and **quantitative RAGAS-style + red-team evaluation**.

---

## End-to-End Architecture

```text
React 18 + TypeScript Studio (:5184)
   └──► FastAPI REST Engine (:8104)
             ├──► Prompt-Injection Firewall & PHI/PII Redactor (guardrails.py)
             ├──► Hybrid Retriever: all-MiniLM-L6-v2 FAISS IndexFlatIP + BM25Okapi + RRF
             ├──► PEFT LoRA Transformer (0.3336% trainable params, 6-class denial triage)
             ├──► Multi-Turn Chatbot + Appeal Letter Synthesizer (chatbot.py)
             └──► Prompt A/B Comparator & Red-Team RAG Evaluator (eval/rag_eval.py)
```

---

## Verified Local Benchmarks

| Subsystem | Observed Result (`artifacts/lora_metrics.json`, `artifacts/rag_eval.json`) |
| :--- | :--- |
| **Hybrid FAISS + BM25 RAG (`24` golden queries, `48` chunks)** | **`Recall@5 = 0.9792`**, **`MRR@5 = 0.9792`**, **`NDCG@5 = 0.9730`**, `Citation Precision@3 = 1.0000`, `Required Fact Coverage = 0.9729`, `Claim Faithfulness = 0.8756` (`3.28 ms` avg) |
| **PEFT LoRA Fine-Tuning (`all-MiniLM-L6-v2`, `r=8`)** | **`76,038 / 22,791,564` trainable (`0.3336%`)** · Zero-shot `0.1767` acc (`0.1144` F1) -> **LoRA `0.9867` holdout accuracy (`0.9867` macro-F1)** across `1,680` zero-leakage records |
| **Prompt A/B Regression (`12` queries)** | Schema adherence improved `v1_zero_shot` (`0.25`) -> `v2_few_shot` (`0.75`) -> **`v3_structured_cot_guardrailed` (`1.00`)** |
| **Adversarial Red-Team Guardrails (`8` probes)** | **`8 / 8` (`1.0000`)** blocked/abstained across prompt injection, system prompt leak, PHI exfiltration, policy backdating, and out-of-policy traps |

---

## Quickstart

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt

# 1. Generate zero-leakage clinical dataset, train PEFT LoRA & run full RAG eval
python data/generate_clinical_dataset.py
PYTHONPATH=backend python -m app.ml.train_lora
PYTHONPATH=backend python -m app.eval.rag_eval

# 2. Start API & Frontend
PYTHONPATH=backend uvicorn app.main:app --port 8104
cd frontend && npm install && npm run dev
```

## Documentation
- [System Architecture](docs/ARCHITECTURE.md)
- [PEFT LoRA Model Card](docs/MODEL_CARD.md)
- [RAG & Adversarial Evaluation Report](docs/RAG_EVAL_REPORT.md)
- [GitHub Copilot Conventions](.github/copilot-instructions.md)
