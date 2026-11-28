# GitHub Copilot & Engineering Conventions — CareAuth RAG Studio

## Architecture Principles
- Keep `backend/app/rag/` strictly grounded in retrieved policy chunks under `data/policies/`. Never fabricate CPT codes or coverage rules.
- Maintain zero cross-split template/text leakage in `backend/app/ml/dataset.py`; verify with `verify_zero_leakage()` before any LoRA training run.
- All prompt injection, PHI/PII redaction, and out-of-policy abstention rules reside in `backend/app/rag/guardrails.py`.

## Verification Commands
- Lint: `ruff check backend data`
- Unit & API tests: `CAREAUTH_TEST_LIGHTWEIGHT=1 pytest`
- Full LoRA + RAG eval: `PYTHONPATH=backend python -m app.ml.train_lora && PYTHONPATH=backend python -m app.eval.rag_eval`
- Frontend typecheck & bundle: `cd frontend && npm run build`
