"""FastAPI application entrypoint for CareAuth RAG Studio."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import Settings, get_settings
from app.ml.train_lora import PriorAuthClassifier
from app.rag.chatbot import PriorAuthChatbot
from app.rag.chunker import load_policies
from app.rag.prompt_lab import compare_prompt_strategies
from app.rag.retriever import HybridPolicyRetriever
from app.schemas import (
    AppealRequest,
    AppealResponse,
    ChatRequest,
    ChatResponse,
    ClassifyRequest,
    ClassifyResponse,
    PolicySummary,
    PromptCompareRequest,
    PromptCompareResponse,
    RetrieveRequest,
    RetrieveResponse,
)


@dataclass
class AppRuntime:
    settings: Settings
    summaries: list[PolicySummary]
    retriever: HybridPolicyRetriever
    classifier: PriorAuthClassifier
    chatbot: PriorAuthChatbot


def build_runtime(settings: Settings | None = None) -> AppRuntime:
    """Initialize policy chunks, hybrid FAISS/BM25 index, LoRA classifier, and chatbot."""
    cfg = settings or get_settings()
    summaries, chunks = load_policies(cfg.policies_dir)
    use_hash = cfg.careauth_use_hash_embeddings or os.environ.get("CAREAUTH_TEST_LIGHTWEIGHT") == "1"
    retriever = HybridPolicyRetriever(
        chunks,
        embedding_model=cfg.careauth_embedding_model,
        use_hash_embeddings=use_hash,
    )
    classifier = PriorAuthClassifier(
        base_model=cfg.careauth_lora_base_model,
        adapter_dir=cfg.lora_adapter_dir,
        lightweight_fallback=os.environ.get("CAREAUTH_TEST_LIGHTWEIGHT") == "1",
    )
    policies_by_id = {p.policy_id: p for p in summaries}
    chatbot = PriorAuthChatbot(retriever=retriever, classifier=classifier, policies_by_id=policies_by_id)
    return AppRuntime(
        settings=cfg,
        summaries=summaries,
        retriever=retriever,
        classifier=classifier,
        chatbot=chatbot,
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create configured FastAPI app instance."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.runtime = build_runtime(settings)
        yield

    app = FastAPI(
        title="CareAuth RAG Studio API",
        version="1.0.0",
        description="Clinical Prior-Authorization PEFT LoRA, Hybrid FAISS/BM25 RAG & Evaluation API",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _rt() -> AppRuntime:
        if not hasattr(app.state, "runtime"):
            app.state.runtime = build_runtime(settings)
        return app.state.runtime

    @app.get("/api/health")
    def health() -> dict:
        rt = _rt()
        return {
            "status": "ok",
            "service": "careauth-rag-studio",
            "policy_count": len(rt.summaries),
            "chunk_count": len(rt.retriever.chunks),
            "embedding_backend": (
                "hash-fallback"
                if rt.retriever.embedder.use_hash_fallback
                else rt.retriever.embedder.model_name
            ),
            "classifier_source": rt.classifier.model_source,
        }

    @app.get("/api/policies", response_model=list[PolicySummary])
    def list_policies() -> list[PolicySummary]:
        return _rt().summaries

    @app.post("/api/retrieve", response_model=RetrieveResponse)
    def retrieve_policies(req: RetrieveRequest) -> RetrieveResponse:
        rt = _rt()
        results = rt.retriever.retrieve(
            req.query,
            top_k=req.top_k,
            mode=req.mode,
            policy_filter=req.policy_filter,
        )
        return RetrieveResponse(query=req.query, mode=req.mode, results=results)

    @app.post("/api/classify", response_model=ClassifyResponse)
    def classify_clinical_note(req: ClassifyRequest) -> ClassifyResponse:
        return _rt().classifier.classify(req.clinical_text)

    @app.post("/api/chat", response_model=ChatResponse)
    def chat_turn(req: ChatRequest) -> ChatResponse:
        return _rt().chatbot.chat(req)

    @app.post("/api/chat/appeal", response_model=AppealResponse)
    def build_appeal(req: AppealRequest) -> AppealResponse:
        return _rt().chatbot.generate_appeal(req)

    @app.post("/api/prompts/compare", response_model=PromptCompareResponse)
    def compare_prompts(req: PromptCompareRequest) -> PromptCompareResponse:
        rt = _rt()
        chunks = rt.retriever.retrieve(req.query, top_k=req.top_k, mode="hybrid")
        outputs = compare_prompt_strategies(req.query, chunks)
        return PromptCompareResponse(
            query=req.query,
            retrieved_policies=list(dict.fromkeys(c.policy_id for c in chunks)),
            strategies=outputs,
        )

    @app.get("/api/eval/summary")
    def get_eval_summary() -> dict:
        rt = _rt()
        rag_eval = {}
        lora_metrics = {}
        if rt.settings.rag_eval_path.exists():
            rag_eval = json.loads(rt.settings.rag_eval_path.read_text(encoding="utf-8"))
        if rt.settings.lora_metrics_path.exists():
            lora_metrics = json.loads(rt.settings.lora_metrics_path.read_text(encoding="utf-8"))
        return {"rag_eval": rag_eval, "lora_metrics": lora_metrics}

    @app.get("/api/lora/metrics")
    def get_lora_metrics() -> dict:
        rt = _rt()
        if not rt.settings.lora_metrics_path.exists():
            return {"status": "not_trained"}
        return json.loads(rt.settings.lora_metrics_path.read_text(encoding="utf-8"))

    return app


app = create_app()
