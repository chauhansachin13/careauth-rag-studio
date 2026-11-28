"""Hybrid FAISS dense + BM25 lexical + Reciprocal Rank Fusion (RRF) retriever."""

from __future__ import annotations

import hashlib
import os
import re
from typing import Literal

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from app.schemas import PolicyChunkSchema, RetrievedChunk

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
faiss.omp_set_num_threads(1)

TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)?")
POLICY_ID_RE = re.compile(r"\bPOL-[A-Z]+-\d{3}\b", re.IGNORECASE)
CPT_RE = re.compile(r"\b(?:[A-Z]\d{4}|\d{5}|0900)\b")


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class DenseEmbedder:
    """Transformer mean-pooled embedder with optional lightweight hash fallback for offline tests."""

    def __init__(self, model_name: str, use_hash_fallback: bool = False) -> None:
        self.model_name = model_name
        self.use_hash_fallback = use_hash_fallback
        self._tokenizer = None
        self._model = None
        self._torch = None
        self.dim = 384

        if not use_hash_fallback:
            self._load_transformer()

    def _load_transformer(self) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        local_only = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, local_files_only=True
            )
            self._model = AutoModel.from_pretrained(self.model_name, local_files_only=True)
        except Exception:
            if local_only:
                self.use_hash_fallback = True
                return
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(self.model_name)

        self._model.eval()
        self.dim = int(self._model.config.hidden_size)

    def _hash_embed(self, texts: list[str]) -> np.ndarray:
        """Deterministic n-gram projection embedding used only when hash mode is enabled."""
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = _tokenize(text)
            for idx, tok in enumerate(tokens):
                for ngram in (tok, f"{tok}_{tokens[idx + 1]}" if idx + 1 < len(tokens) else tok):
                    digest = hashlib.blake2b(ngram.encode("utf-8"), digest_size=8).digest()
                    bucket = int.from_bytes(digest[:4], "little") % self.dim
                    sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                    mat[row_idx, bucket] += sign
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return (mat / norms).astype(np.float32)

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts to L2-normalized float32 embeddings."""
        if self.use_hash_fallback or self._model is None or self._tokenizer is None:
            return self._hash_embed(texts)

        torch = self._torch
        assert torch is not None
        encoded = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=384,
            return_tensors="pt",
        )
        with torch.no_grad():
            outputs = self._model(**encoded)
            mask = encoded["attention_mask"].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
            summed = torch.sum(outputs.last_hidden_state * mask, dim=1)
            counts = torch.clamp(mask.sum(dim=1), min=1e-9)
            pooled = torch.nn.functional.normalize(summed / counts, p=2, dim=1)
        return pooled.cpu().numpy().astype(np.float32)


class HybridPolicyRetriever:
    """Combines FAISS dense inner-product index, BM25Okapi lexical index, and RRF fusion."""

    def __init__(
        self,
        chunks: list[PolicyChunkSchema],
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        use_hash_embeddings: bool = False,
    ) -> None:
        self.chunks = chunks
        self.embedder = DenseEmbedder(embedding_model, use_hash_fallback=use_hash_embeddings)

        corpus_texts = [
            f"{c.policy_id} {c.policy_title} {c.section_title} {' '.join(c.cpt_codes)}\n{c.content}"
            for c in chunks
        ]
        self.embeddings = self.embedder.encode(corpus_texts)
        self.faiss_index = faiss.IndexFlatIP(self.embeddings.shape[1])
        self.faiss_index.add(self.embeddings)

        self._tokenized_docs = [_tokenize(txt) for txt in corpus_texts]
        self.bm25 = BM25Okapi(self._tokenized_docs)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: Literal["hybrid", "dense", "bm25"] = "hybrid",
        policy_filter: str | None = None,
        rrf_k: int = 30,
    ) -> list[RetrievedChunk]:
        """Search policy chunks with dense, BM25, or metadata-boosted RRF hybrid retrieval."""
        if not self.chunks:
            return []

        n_chunks = len(self.chunks)
        q_vec = self.embedder.encode([query])
        dense_sims, dense_indices = self.faiss_index.search(q_vec, n_chunks)
        dense_score_by_idx: dict[int, float] = {}
        dense_rank_by_idx: dict[int, int] = {}
        for rank, idx in enumerate(dense_indices[0].tolist(), start=1):
            if idx >= 0:
                dense_score_by_idx[idx] = float(dense_sims[0][rank - 1])
                dense_rank_by_idx[idx] = rank

        q_tokens = _tokenize(query)
        bm25_raw = self.bm25.get_scores(q_tokens)
        bm25_order = np.argsort(-bm25_raw).tolist()
        bm25_rank_by_idx = {idx: rank for rank, idx in enumerate(bm25_order, start=1)}

        query_cpts = set(CPT_RE.findall(query.upper()))
        query_pols = {p.upper() for p in POLICY_ID_RE.findall(query)}

        scored_items: list[tuple[float, RetrievedChunk]] = []
        for idx, chunk in enumerate(self.chunks):
            if policy_filter and chunk.policy_id.upper() != policy_filter.upper():
                continue

            d_rank = dense_rank_by_idx.get(idx, n_chunks)
            b_rank = bm25_rank_by_idx.get(idx, n_chunks)
            d_score = dense_score_by_idx.get(idx, 0.0)
            b_score = float(bm25_raw[idx])

            cpt_overlap = len(query_cpts & {c.upper() for c in chunk.cpt_codes})
            pol_match = 1 if chunk.policy_id.upper() in query_pols else 0
            metadata_boost = 0.012 * cpt_overlap + 0.015 * pol_match

            if mode == "dense":
                final_score = d_score + metadata_boost * 0.1
            elif mode == "bm25":
                final_score = b_score + metadata_boost * 10.0
            else:
                final_score = (1.0 / (rrf_k + d_rank)) + (1.0 / (rrf_k + b_rank)) + metadata_boost

            scored_items.append(
                (
                    final_score,
                    RetrievedChunk(
                        chunk_id=chunk.chunk_id,
                        policy_id=chunk.policy_id,
                        policy_title=chunk.policy_title,
                        specialty=chunk.specialty,
                        section_title=chunk.section_title,
                        cpt_codes=chunk.cpt_codes,
                        prerequisites=chunk.prerequisites,
                        exclusion_clauses=chunk.exclusion_clauses,
                        content=chunk.content,
                        rrf_score=round(final_score, 6),
                        dense_score=round(d_score, 4),
                        bm25_score=round(b_score, 4),
                        metadata_boost=round(metadata_boost, 4),
                        dense_rank=d_rank,
                        bm25_rank=b_rank,
                    ),
                )
            )

        scored_items.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored_items[:top_k]]
