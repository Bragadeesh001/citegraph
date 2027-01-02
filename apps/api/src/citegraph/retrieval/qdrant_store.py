from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

from qdrant_client import AsyncQdrantClient, models

from citegraph.auth.dependencies import AuthContext
from citegraph.config import Settings, get_settings
from citegraph.embeddings.fastembed_provider import (
    DistanceMetric,
    EmbeddingProvider,
    SparseVector,
)

SparseMode = Literal["bm25", "splade", "both"]

_DISTANCE_MAP: dict[DistanceMetric, models.Distance] = {
    "cosine": models.Distance.COSINE,
    "dot": models.Distance.DOT,
    "euclid": models.Distance.EUCLID,
}


def map_distance_metric(metric: DistanceMetric) -> models.Distance:
    mapped = _DISTANCE_MAP.get(metric)
    if mapped is None:
        raise ValueError(f"Unsupported dense distance metric: {metric!r}")
    return mapped


def _date_to_int(value: date | str) -> int:
    if isinstance(value, date):
        return value.year * 10000 + value.month * 100 + value.day
    cleaned = value.strip()[:10]
    parsed = date.fromisoformat(cleaned)
    return parsed.year * 10000 + parsed.month * 100 + parsed.day


@dataclass(frozen=True, slots=True)
class QdrantChunkRecord:
    chunk_id: str
    document_id: str
    document_version_id: str
    parent_chunk_id: str | None
    tenant_id: str
    allowed_roles: list[str]
    doc_type: str
    effective_date: str
    is_active: bool
    chunk_index: int
    text: str
    char_start: int
    char_end: int
    page_number: int | None
    section_path: str
    clause_id: str | None
    chunk_hash: str
    context_prefix: str | None
    dense_vector: list[float]
    bm25_vector: SparseVector
    splade_vector: SparseVector
    colbert_vectors: list[list[float]]


@dataclass(frozen=True, slots=True)
class QdrantSearchHit:
    chunk_id: str
    document_id: str
    document_version_id: str
    parent_chunk_id: str | None
    tenant_id: str
    allowed_roles: list[str]
    doc_type: str
    effective_date: str
    is_active: bool
    chunk_index: int
    text: str
    char_start: int
    char_end: int
    page_number: int | None
    section_path: str
    clause_id: str | None
    chunk_hash: str
    context_prefix: str | None
    score: float


class QdrantStore:
    """Qdrant hybrid store (dense + BM25 + SPLADE + ColBERT MaxSim) with pre-retrieval ACLs."""

    def __init__(
        self,
        *,
        url: str | None = None,
        collection_name: str | None = None,
        client: AsyncQdrantClient | None = None,
        settings: Settings | None = None,
    ) -> None:
        cfg = settings or get_settings()
        resolved_url = url or cfg.qdrant_url or cfg.require_vector_graph()[0]
        self.collection_name = collection_name or cfg.qdrant_collection
        self._owns_client = client is None
        self._client = client or AsyncQdrantClient(url=resolved_url)

    @property
    def client(self) -> AsyncQdrantClient:
        return self._client

    async def close(self) -> None:
        if self._owns_client:
            await self._client.close()

    async def ready(self) -> bool:
        try:
            await self._client.get_collections()
            return True
        except Exception:
            return False

    async def ensure_collection(self, embeddings: EmbeddingProvider) -> None:
        """Create or verify collection from EmbeddingProvider contract + ACL payload indexes."""
        dense_dim = embeddings.dense_dimension
        dense_distance = map_distance_metric(embeddings.dense_distance)
        colbert_dim = embeddings.colbert_dimension

        exists = await self._client.collection_exists(self.collection_name)
        if not exists:
            await self._client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "dense": models.VectorParams(
                        size=dense_dim,
                        distance=dense_distance,
                    ),
                    "colbert": models.VectorParams(
                        size=colbert_dim,
                        distance=models.Distance.COSINE,
                        multivector_config=models.MultiVectorConfig(
                            comparator=models.MultiVectorComparator.MAX_SIM
                        ),
                    ),
                },
                sparse_vectors_config={
                    "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF),
                    "splade": models.SparseVectorParams(),
                },
            )
        else:
            info = await self._client.get_collection(self.collection_name)
            vectors = info.config.params.vectors
            if isinstance(vectors, dict):
                dense_cfg = vectors.get("dense")
                colbert_cfg = vectors.get("colbert")
                if dense_cfg is None or dense_cfg.size != dense_dim:
                    raise ValueError(
                        f"Qdrant collection '{self.collection_name}' dense dimension mismatch: "
                        f"expected {dense_dim}, found {dense_cfg.size if dense_cfg else None}"
                    )
                if dense_cfg.distance != dense_distance:
                    raise ValueError(
                        f"Qdrant collection '{self.collection_name}' dense distance mismatch: "
                        f"expected {dense_distance}, found {dense_cfg.distance}"
                    )
                if colbert_cfg is None or colbert_cfg.size != colbert_dim:
                    raise ValueError(
                        f"Qdrant collection '{self.collection_name}' colbert dimension mismatch: "
                        f"expected {colbert_dim}, found {colbert_cfg.size if colbert_cfg else None}"
                    )

        payload_indexes: list[tuple[str, models.PayloadSchemaType]] = [
            ("tenant_id", models.PayloadSchemaType.KEYWORD),
            ("allowed_roles", models.PayloadSchemaType.KEYWORD),
            ("doc_type", models.PayloadSchemaType.KEYWORD),
            ("is_active", models.PayloadSchemaType.BOOL),
            ("document_id", models.PayloadSchemaType.KEYWORD),
            ("document_version_id", models.PayloadSchemaType.KEYWORD),
            ("effective_date_int", models.PayloadSchemaType.INTEGER),
        ]
        for field_name, field_schema in payload_indexes:
            await self._client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field_name,
                field_schema=field_schema,
                wait=True,
            )

    def build_acl_filter(
        self,
        auth: AuthContext,
        *,
        doc_types: Sequence[str] | None = None,
        as_of_date: date | None = None,
        include_historical: bool = False,
    ) -> models.Filter:
        """Build mandatory pre-retrieval ACL Filter strictly locked to verified AuthContext."""
        conditions: list[models.Condition] = [
            models.FieldCondition(
                key="tenant_id",
                match=models.MatchValue(value=auth.tenant_id),
            ),
            models.FieldCondition(
                key="allowed_roles",
                match=models.MatchAny(any=list(auth.roles)),
            ),
        ]
        if not include_historical:
            conditions.append(
                models.FieldCondition(
                    key="is_active",
                    match=models.MatchValue(value=True),
                )
            )
        if doc_types:
            conditions.append(
                models.FieldCondition(
                    key="doc_type",
                    match=models.MatchAny(any=list(doc_types)),
                )
            )
        if as_of_date is not None:
            conditions.append(
                models.FieldCondition(
                    key="effective_date_int",
                    range=models.Range(lte=float(_date_to_int(as_of_date))),
                )
            )
        return models.Filter(must=conditions)

    async def upsert_chunks(self, records: Sequence[QdrantChunkRecord]) -> int:
        if not records:
            return 0
        points: list[models.PointStruct] = []
        for rec in records:
            vector_payload: dict[str, Any] = {
                "dense": list(rec.dense_vector),
                "colbert": [list(row) for row in rec.colbert_vectors],
                "bm25": models.SparseVector(
                    indices=list(rec.bm25_vector.indices),
                    values=list(rec.bm25_vector.values),
                ),
                "splade": models.SparseVector(
                    indices=list(rec.splade_vector.indices),
                    values=list(rec.splade_vector.values),
                ),
            }
            payload: dict[str, Any] = {
                "chunk_id": rec.chunk_id,
                "document_id": rec.document_id,
                "document_version_id": rec.document_version_id,
                "parent_chunk_id": rec.parent_chunk_id,
                "tenant_id": rec.tenant_id,
                "allowed_roles": list(rec.allowed_roles),
                "doc_type": rec.doc_type,
                "effective_date": rec.effective_date,
                "effective_date_int": _date_to_int(rec.effective_date),
                "is_active": rec.is_active,
                "chunk_index": rec.chunk_index,
                "text": rec.text,
                "char_start": rec.char_start,
                "char_end": rec.char_end,
                "page_number": rec.page_number,
                "section_path": rec.section_path,
                "clause_id": rec.clause_id,
                "chunk_hash": rec.chunk_hash,
                "context_prefix": rec.context_prefix,
            }
            points.append(
                models.PointStruct(
                    id=rec.chunk_id,
                    vector=vector_payload,
                    payload=payload,
                )
            )

        await self._client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )
        return len(points)

    async def deactivate_version(
        self,
        *,
        tenant_id: str,
        document_version_id: str,
    ) -> None:
        version_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="tenant_id",
                    match=models.MatchValue(value=tenant_id),
                ),
                models.FieldCondition(
                    key="document_version_id",
                    match=models.MatchValue(value=document_version_id),
                ),
            ]
        )
        await self._client.set_payload(
            collection_name=self.collection_name,
            payload={"is_active": False},
            points=models.FilterSelector(filter=version_filter),
            wait=True,
        )

    async def delete_document(self, *, tenant_id: str, document_id: str) -> None:
        doc_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="tenant_id",
                    match=models.MatchValue(value=tenant_id),
                ),
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id),
                ),
            ]
        )
        await self._client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(filter=doc_filter),
            wait=True,
        )

    async def delete_tenant_points(self, *, tenant_id: str) -> None:
        tenant_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="tenant_id",
                    match=models.MatchValue(value=tenant_id),
                )
            ]
        )
        await self._client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(filter=tenant_filter),
            wait=True,
        )

    async def count_tenant_points(self, *, tenant_id: str) -> int:
        result = await self._client.count(
            collection_name=self.collection_name,
            count_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="tenant_id",
                        match=models.MatchValue(value=tenant_id),
                    )
                ]
            ),
            exact=True,
        )
        return int(result.count)

    async def hybrid_search(
        self,
        *,
        auth: AuthContext,
        dense_vector: Sequence[float],
        bm25_vector: SparseVector | None = None,
        splade_vector: SparseVector | None = None,
        colbert_vectors: Sequence[Sequence[float]] | None = None,
        sparse_mode: SparseMode = "both",
        use_colbert_rescore: bool = False,
        limit: int = 10,
        prefetch_limit: int = 30,
        doc_types: Sequence[str] | None = None,
        as_of_date: date | None = None,
        include_historical: bool = False,
    ) -> list[QdrantSearchHit]:
        """Run pre-filtered hybrid dense+BM25/SPLADE RRF search with optional ColBERT MaxSim."""
        if not auth.roles or limit <= 0:
            return []

        acl_filter = self.build_acl_filter(
            auth,
            doc_types=doc_types,
            as_of_date=as_of_date,
            include_historical=include_historical,
        )
        branch_limit = max(limit, prefetch_limit)
        prefetches: list[models.Prefetch] = [
            models.Prefetch(
                query=list(dense_vector),
                using="dense",
                filter=acl_filter,
                limit=branch_limit,
            )
        ]

        if sparse_mode in ("bm25", "both") and bm25_vector is not None and bm25_vector.indices:
            prefetches.append(
                models.Prefetch(
                    query=models.SparseVector(
                        indices=list(bm25_vector.indices),
                        values=list(bm25_vector.values),
                    ),
                    using="bm25",
                    filter=acl_filter,
                    limit=branch_limit,
                )
            )

        if (
            sparse_mode in ("splade", "both")
            and splade_vector is not None
            and splade_vector.indices
        ):
            prefetches.append(
                models.Prefetch(
                    query=models.SparseVector(
                        indices=list(splade_vector.indices),
                        values=list(splade_vector.values),
                    ),
                    using="splade",
                    filter=acl_filter,
                    limit=branch_limit,
                )
            )

        if use_colbert_rescore and colbert_vectors:
            rrf_stage = models.Prefetch(
                prefetch=prefetches,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=max(limit * 3, branch_limit),
            )
            response = await self._client.query_points(
                collection_name=self.collection_name,
                prefetch=[rrf_stage],
                query=[list(row) for row in colbert_vectors],
                using="colbert",
                query_filter=acl_filter,
                limit=limit,
                with_payload=True,
            )
        else:
            response = await self._client.query_points(
                collection_name=self.collection_name,
                prefetch=prefetches,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                query_filter=acl_filter,
                limit=limit,
                with_payload=True,
            )

        hits: list[QdrantSearchHit] = []
        for point in response.points:
            payload = point.payload or {}
            hits.append(
                QdrantSearchHit(
                    chunk_id=str(payload.get("chunk_id", point.id)),
                    document_id=str(payload.get("document_id", "")),
                    document_version_id=str(payload.get("document_version_id", "")),
                    parent_chunk_id=(
                        str(payload["parent_chunk_id"])
                        if payload.get("parent_chunk_id") is not None
                        else None
                    ),
                    tenant_id=str(payload.get("tenant_id", "")),
                    allowed_roles=[str(r) for r in payload.get("allowed_roles", [])],
                    doc_type=str(payload.get("doc_type", "")),
                    effective_date=str(payload.get("effective_date", "")),
                    is_active=bool(payload.get("is_active", True)),
                    chunk_index=int(payload.get("chunk_index", 0)),
                    text=str(payload.get("text", "")),
                    char_start=int(payload.get("char_start", 0)),
                    char_end=int(payload.get("char_end", 0)),
                    page_number=(
                        int(payload["page_number"])
                        if payload.get("page_number") is not None
                        else None
                    ),
                    section_path=str(payload.get("section_path", "")),
                    clause_id=(
                        str(payload["clause_id"]) if payload.get("clause_id") is not None else None
                    ),
                    chunk_hash=str(payload.get("chunk_hash", "")),
                    context_prefix=(
                        str(payload["context_prefix"])
                        if payload.get("context_prefix") is not None
                        else None
                    ),
                    score=float(point.score),
                )
            )
        return hits
