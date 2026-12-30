import asyncio
import hashlib
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from citegraph.config import Settings, get_settings

DistanceMetric = Literal["cosine", "dot", "euclid"]

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "into",
        "not",
        "but",
        "you",
        "your",
        "our",
        "its",
        "can",
        "will",
        "shall",
        "may",
    }
)
_SPARSE_VOCAB_MOD = 1_000_000


@dataclass(frozen=True, slots=True)
class SparseVector:
    indices: list[int]
    values: list[float]


@runtime_checkable
class EmbeddingProvider(Protocol):
    dense_model_name: str
    dense_dimension: int
    dense_distance: DistanceMetric
    colbert_dimension: int

    async def embed_dense(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_bm25(self, texts: Sequence[str]) -> list[SparseVector]: ...

    async def embed_splade(self, texts: Sequence[str]) -> list[SparseVector]: ...

    async def embed_colbert(self, texts: Sequence[str]) -> list[list[list[float]]]: ...

    async def rerank(self, query: str, passages: Sequence[str]) -> list[float]: ...

    def score_colbert(
        self,
        query_vecs: Sequence[Sequence[float]],
        doc_vecs: Sequence[Sequence[float]],
    ) -> float: ...


def compute_colbert_maxsim(
    query_vecs: Sequence[Sequence[float]],
    doc_vecs: Sequence[Sequence[float]],
) -> float:
    """Compute MaxSim late-interaction score averaged over query token vectors."""
    if not query_vecs or not doc_vecs:
        return 0.0
    q_mat = np.asarray(query_vecs, dtype=np.float32)
    d_mat = np.asarray(doc_vecs, dtype=np.float32)
    if q_mat.ndim != 2 or d_mat.ndim != 2 or q_mat.shape[1] != d_mat.shape[1]:
        return 0.0
    q_norms = np.linalg.norm(q_mat, axis=1, keepdims=True)
    d_norms = np.linalg.norm(d_mat, axis=1, keepdims=True)
    q_unit = np.divide(q_mat, np.where(q_norms == 0.0, 1.0, q_norms))
    d_unit = np.divide(d_mat, np.where(d_norms == 0.0, 1.0, d_norms))
    sim_matrix = q_unit @ d_unit.T
    max_per_query_token = np.max(sim_matrix, axis=1)
    return float(np.mean(max_per_query_token))


def _extract_tokens(text: str) -> list[str]:
    raw = _TOKEN_RE.findall(text.lower())
    filtered = [tok for tok in raw if tok not in _STOPWORDS]
    return filtered or raw or ["empty"]


def _hash_token_to_vector(tokens: Sequence[str], dimension: int) -> list[float]:
    vec = np.zeros(dimension, dtype=np.float32)
    counts = Counter(tokens)
    for token, count in counts.items():
        weight = 1.0 + math.log1p(float(count))
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        for slot in range(4):
            offset = slot * 4
            bucket = int.from_bytes(digest[offset : offset + 4], "big") % dimension
            sign = 1.0 if (digest[16 + slot] & 1) == 0 else -1.0
            vec[bucket] += sign * weight
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        vec[0] = 1.0
        return [float(x) for x in vec.tolist()]
    vec = vec / norm
    return [float(x) for x in vec.tolist()]


def _sparse_bucket(token: str, *, salt: str = "") -> int:
    digest = hashlib.sha256(f"{salt}:{token}".encode()).digest()
    return int.from_bytes(digest[:4], "big") % _SPARSE_VOCAB_MOD


class FakeEmbeddingProvider:
    """Deterministic zero-network provider mirroring FastEmbed's model contracts."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        dense_dimension: int = 384,
        dense_distance: DistanceMetric = "cosine",
        colbert_dimension: int = 128,
    ) -> None:
        cfg = settings or get_settings()
        self.dense_model_name = cfg.dense_embedding_model
        self.dense_dimension = dense_dimension
        self.dense_distance: DistanceMetric = dense_distance
        self.colbert_dimension = colbert_dimension

    async def embed_dense(self, texts: Sequence[str]) -> list[list[float]]:
        return [
            _hash_token_to_vector(_extract_tokens(text), self.dense_dimension) for text in texts
        ]

    async def embed_bm25(self, texts: Sequence[str]) -> list[SparseVector]:
        results: list[SparseVector] = []
        for text in texts:
            counts = Counter(_extract_tokens(text))
            buckets: dict[int, float] = {}
            for token, count in counts.items():
                idx = _sparse_bucket(token, salt="bm25")
                buckets[idx] = buckets.get(idx, 0.0) + float(count)
            sorted_items = sorted(buckets.items())
            results.append(
                SparseVector(
                    indices=[idx for idx, _ in sorted_items],
                    values=[val for _, val in sorted_items],
                )
            )
        return results

    async def embed_splade(self, texts: Sequence[str]) -> list[SparseVector]:
        results: list[SparseVector] = []
        for text in texts:
            tokens = _extract_tokens(text)
            counts = Counter(tokens)
            buckets: dict[int, float] = {}
            for token, count in counts.items():
                primary = _sparse_bucket(token, salt="splade")
                buckets[primary] = buckets.get(primary, 0.0) + math.log1p(float(count))
                if len(token) >= 5:
                    stem = _sparse_bucket(token[:5], salt="splade_stem")
                    buckets[stem] = buckets.get(stem, 0.0) + 0.5 * math.log1p(float(count))
            sorted_items = sorted(buckets.items())
            results.append(
                SparseVector(
                    indices=[idx for idx, _ in sorted_items],
                    values=[val for _, val in sorted_items],
                )
            )
        return results

    async def embed_colbert(self, texts: Sequence[str]) -> list[list[list[float]]]:
        results: list[list[list[float]]] = []
        for text in texts:
            tokens = _extract_tokens(text)[:32]
            token_vecs = [_hash_token_to_vector([tok], self.colbert_dimension) for tok in tokens]
            results.append(token_vecs)
        return results

    async def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        query_tokens = set(_extract_tokens(query))
        q_vec = np.asarray(
            _hash_token_to_vector(list(query_tokens), self.dense_dimension),
            dtype=np.float32,
        )
        scores: list[float] = []
        for passage in passages:
            p_tokens = set(_extract_tokens(passage))
            p_vec = np.asarray(
                _hash_token_to_vector(list(p_tokens), self.dense_dimension),
                dtype=np.float32,
            )
            cosine = max(0.0, float(np.dot(q_vec, p_vec)))
            overlap = len(query_tokens.intersection(p_tokens)) / max(1, len(query_tokens))
            scores.append(round(0.6 * cosine + 0.4 * overlap, 6))
        return scores

    def score_colbert(
        self,
        query_vecs: Sequence[Sequence[float]],
        doc_vecs: Sequence[Sequence[float]],
    ) -> float:
        return compute_colbert_maxsim(query_vecs, doc_vecs)


def _lookup_fastembed_dimension(
    model_list: Sequence[dict[str, Any]], model_name: str, fallback: int
) -> int:
    for entry in model_list:
        if entry.get("model") == model_name:
            dim = entry.get("dim")
            if isinstance(dim, int) and dim > 0:
                return dim
    return fallback


class FastEmbedProvider:
    """Local ONNX FastEmbed provider with lazy model loading and dynamic model contracts."""

    def __init__(self, settings: Settings | None = None) -> None:
        from fastembed import LateInteractionTextEmbedding, TextEmbedding

        self._settings = settings or get_settings()
        self.dense_model_name = self._settings.dense_embedding_model
        self.dense_dimension = _lookup_fastembed_dimension(
            TextEmbedding.list_supported_models(),
            self.dense_model_name,
            fallback=384,
        )
        self.dense_distance: DistanceMetric = "cosine"
        self.colbert_dimension = _lookup_fastembed_dimension(
            LateInteractionTextEmbedding.list_supported_models(),
            self._settings.colbert_model,
            fallback=128,
        )
        self._dense_model: Any | None = None
        self._bm25_model: Any | None = None
        self._splade_model: Any | None = None
        self._colbert_model: Any | None = None
        self._reranker_model: Any | None = None

    def _get_dense(self) -> Any:
        if self._dense_model is None:
            from fastembed import TextEmbedding

            self._dense_model = TextEmbedding(model_name=self.dense_model_name)
        return self._dense_model

    def _get_bm25(self) -> Any:
        if self._bm25_model is None:
            from fastembed import SparseTextEmbedding

            self._bm25_model = SparseTextEmbedding(model_name=self._settings.sparse_embedding_model)
        return self._bm25_model

    def _get_splade(self) -> Any:
        if self._splade_model is None:
            from fastembed import SparseTextEmbedding

            self._splade_model = SparseTextEmbedding(
                model_name=self._settings.splade_embedding_model
            )
        return self._splade_model

    def _get_colbert(self) -> Any:
        if self._colbert_model is None:
            from fastembed import LateInteractionTextEmbedding

            self._colbert_model = LateInteractionTextEmbedding(
                model_name=self._settings.colbert_model
            )
        return self._colbert_model

    def _get_reranker(self) -> Any:
        if self._reranker_model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._reranker_model = TextCrossEncoder(model_name=self._settings.reranker_model)
        return self._reranker_model

    async def embed_dense(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []

        def _run() -> list[list[float]]:
            model = self._get_dense()
            return [[float(x) for x in vec.tolist()] for vec in model.embed(list(texts))]

        return await asyncio.to_thread(_run)

    async def embed_bm25(self, texts: Sequence[str]) -> list[SparseVector]:
        if not texts:
            return []

        def _run() -> list[SparseVector]:
            model = self._get_bm25()
            return [
                SparseVector(
                    indices=[int(i) for i in item.indices.tolist()],
                    values=[float(v) for v in item.values.tolist()],
                )
                for item in model.embed(list(texts))
            ]

        return await asyncio.to_thread(_run)

    async def embed_splade(self, texts: Sequence[str]) -> list[SparseVector]:
        if not texts:
            return []

        def _run() -> list[SparseVector]:
            model = self._get_splade()
            return [
                SparseVector(
                    indices=[int(i) for i in item.indices.tolist()],
                    values=[float(v) for v in item.values.tolist()],
                )
                for item in model.embed(list(texts))
            ]

        return await asyncio.to_thread(_run)

    async def embed_colbert(self, texts: Sequence[str]) -> list[list[list[float]]]:
        if not texts:
            return []

        def _run() -> list[list[list[float]]]:
            model = self._get_colbert()
            return [
                [[float(x) for x in row] for row in mat.tolist()]
                for mat in model.embed(list(texts))
            ]

        return await asyncio.to_thread(_run)

    async def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []

        def _run() -> list[float]:
            model = self._get_reranker()
            return [float(score) for score in model.rerank(query, list(passages))]

        return await asyncio.to_thread(_run)

    def score_colbert(
        self,
        query_vecs: Sequence[Sequence[float]],
        doc_vecs: Sequence[Sequence[float]],
    ) -> float:
        return compute_colbert_maxsim(query_vecs, doc_vecs)


def get_embedding_provider(settings: Settings | None = None) -> EmbeddingProvider:
    cfg = settings or get_settings()
    if cfg.embedding_provider == "fastembed":
        return FastEmbedProvider(settings=cfg)
    return FakeEmbeddingProvider(settings=cfg)
