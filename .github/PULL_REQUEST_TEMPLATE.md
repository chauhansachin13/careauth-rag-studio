## Summary
- Describe the clinical RAG, PEFT LoRA, guardrail, or UI improvement.

## Verification Checklist
- [ ] `ruff check backend data` passes cleanly
- [ ] `pytest` passes all unit and FastAPI integration tests
- [ ] `cd frontend && npm run build` compiles with zero TypeScript errors
- [ ] Zero train/val/test leakage verified if clinical dataset was updated
