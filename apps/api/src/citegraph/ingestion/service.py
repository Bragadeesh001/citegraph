import hashlib
import uuid
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

from sqlalchemy import func, literal, select, update
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.types import Text

from citegraph.auth.dependencies import AuthContext
from citegraph.auth.service import VALID_ROLES, write_audit_log
from citegraph.config import Settings, get_settings
from citegraph.db.models import Chunk, Document, DocumentVersion, OutboxEvent
from citegraph.embeddings.fastembed_provider import EmbeddingProvider, get_embedding_provider
from citegraph.gateway.fake import get_llm_gateway
from citegraph.gateway.types import LLMGateway
from citegraph.ingestion.chunkers import (
    chunk_document,
    compute_chunk_hash,
    select_auto_chunking_strategy,
)
from citegraph.ingestion.parsers import parse_document
from citegraph.ingestion.pii import redact_document_async, redact_text
from citegraph.ingestion.types import ChunkingStrategy, ParserProvider

VALID_DOC_TYPES = frozenset({"policy_pdf", "cis_pdf", "runbook_md", "python_code", "internal_memo"})
NEAR_DUPLICATE_THRESHOLD = 0.70
_PII_SUMMARY_KEYS = ("AADHAAR", "PAN", "POLICY_ID", "PHONE", "EMAIL")


class DocumentNotFoundError(LookupError):
    """Raised when a document does not exist or is not accessible to the caller."""


@dataclass(slots=True)
class IngestDocumentInput:
    content: bytes
    filename: str
    mime_type: str | None
    title: str
    doc_type: str
    effective_date: date
    allowed_roles: list[str]
    chunking_strategy: str = "auto"
    document_id: uuid.UUID | None = None
    auto_version: bool = False
    source_uri: str | None = None
    parser_provider: ParserProvider | None = None


@dataclass(slots=True)
class IngestResult:
    document_id: uuid.UUID
    document_version_id: uuid.UUID
    version_number: int
    chunking_strategy: str
    chunk_count: int
    pii_redaction_summary: dict[str, int]
    outbox_status: str
    deduplicated: bool
    near_duplicate_of: uuid.UUID | None = None
    near_duplicate_overlap: float | None = None


@dataclass(slots=True)
class DocumentListItem:
    id: uuid.UUID
    title: str
    doc_type: str
    source_uri: str
    allowed_roles: list[str]
    latest_version_number: int
    latest_effective_date: date | None
    chunking_strategy: str | None
    outbox_status: str | None
    created_at: datetime
    updated_at: datetime


@dataclass(slots=True)
class DocumentDetail:
    document: Document
    versions: list[DocumentVersion]
    outbox_status: str | None


def _normalize_pii_summary(raw_counts: dict[str, Any] | None) -> dict[str, int]:
    source = raw_counts or {}
    return {key: int(source.get(key, 0)) for key in _PII_SUMMARY_KEYS}


def _normalize_roles(roles: list[str]) -> list[str]:
    unique = sorted({role.strip() for role in roles if role.strip()})
    if not unique:
        raise ValueError("allowed_roles must contain at least one role")
    invalid = [role for role in unique if role not in VALID_ROLES]
    if invalid:
        raise ValueError(f"Unsupported role(s) in allowed_roles: {', '.join(invalid)}")
    return unique


async def _find_exact_duplicate(
    session: AsyncSession,
    *,
    tenant_id: str,
    content_hash: str,
    document_id: uuid.UUID | None,
) -> DocumentVersion | None:
    stmt = (
        select(DocumentVersion)
        .join(Document, Document.id == DocumentVersion.document_id)
        .where(
            DocumentVersion.tenant_id == tenant_id,
            DocumentVersion.content_hash == content_hash,
            DocumentVersion.is_active.is_(True),
            Document.is_deleted.is_(False),
        )
        .order_by(DocumentVersion.created_at.desc())
        .limit(1)
    )
    if document_id is not None:
        stmt = stmt.where(DocumentVersion.document_id == document_id)
    result = await session.execute(stmt)
    return result.scalar_one_or_none()


async def _find_near_duplicate(
    session: AsyncSession,
    *,
    tenant_id: str,
    new_hashes: set[str],
) -> tuple[uuid.UUID | None, float | None]:
    if not new_hashes:
        return None, None

    chunk_hash_expr = Chunk.metadata_json["chunk_hash"].astext
    stmt = (
        select(
            Chunk.document_id,
            func.count(func.distinct(chunk_hash_expr)).label("matched"),
        )
        .join(DocumentVersion, DocumentVersion.id == Chunk.document_version_id)
        .join(Document, Document.id == Chunk.document_id)
        .where(
            Chunk.tenant_id == tenant_id,
            DocumentVersion.is_active.is_(True),
            Document.is_deleted.is_(False),
            chunk_hash_expr.in_(list(new_hashes)),
        )
        .group_by(Chunk.document_id)
        .order_by(func.count(func.distinct(chunk_hash_expr)).desc())
        .limit(1)
    )
    row = (await session.execute(stmt)).first()
    if row is None:
        return None, None

    matched_doc_id = row[0]
    matched_count = int(row[1])
    overlap = round(matched_count / len(new_hashes), 4)
    if overlap >= NEAR_DUPLICATE_THRESHOLD:
        return matched_doc_id, overlap
    return None, None


async def _latest_outbox_status(
    session: AsyncSession,
    *,
    tenant_id: str,
    aggregate_id: uuid.UUID,
) -> str | None:
    stmt = (
        select(OutboxEvent.status)
        .where(
            OutboxEvent.tenant_id == tenant_id,
            OutboxEvent.aggregate_id == aggregate_id,
        )
        .order_by(OutboxEvent.created_at.desc())
        .limit(1)
    )
    return (await session.execute(stmt)).scalar_one_or_none()


async def ingest_document(
    session: AsyncSession,
    auth: AuthContext,
    payload: IngestDocumentInput,
    *,
    gateway: LLMGateway | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    settings: Settings | None = None,
) -> IngestResult:
    """Parse, PII-redact, chunk, dedup, and atomically persist document + outbox event."""
    if payload.doc_type not in VALID_DOC_TYPES:
        raise ValueError(
            f"Invalid doc_type '{payload.doc_type}'. Expected one of: {sorted(VALID_DOC_TYPES)}"
        )
    normalized_roles = _normalize_roles(payload.allowed_roles)
    content_hash = hashlib.sha256(payload.content).hexdigest()

    # 1. Exact active tenant-scoped deduplication (independent of filename)
    existing_version = await _find_exact_duplicate(
        session,
        tenant_id=auth.tenant_id,
        content_hash=content_hash,
        document_id=payload.document_id,
    )
    if existing_version is not None:
        chunk_count = int(
            (
                await session.execute(
                    select(func.count(Chunk.id)).where(
                        Chunk.tenant_id == auth.tenant_id,
                        Chunk.document_version_id == existing_version.id,
                    )
                )
            ).scalar_one()
        )
        outbox_status = (
            await _latest_outbox_status(
                session,
                tenant_id=auth.tenant_id,
                aggregate_id=existing_version.id,
            )
            or "pending"
        )
        return IngestResult(
            document_id=existing_version.document_id,
            document_version_id=existing_version.id,
            version_number=existing_version.version_number,
            chunking_strategy=existing_version.chunking_strategy,
            chunk_count=chunk_count,
            pii_redaction_summary=_normalize_pii_summary(existing_version.pii_redaction_summary),
            outbox_status=outbox_status,
            deduplicated=True,
        )

    # 2. Parse + mandatory pre-index PII redaction across 100% of extracted text/tables/charts
    active_settings = settings or get_settings()
    active_gateway = gateway or get_llm_gateway(active_settings)
    active_embedder = embedding_provider or get_embedding_provider(active_settings)

    parsed = await parse_document(
        payload.content,
        filename=payload.filename,
        mime_type=payload.mime_type,
        gateway=active_gateway,
        parser_provider=payload.parser_provider,
        settings=active_settings,
    )
    redacted = await redact_document_async(parsed)
    clean_title, _ = redact_text(payload.title.strip())

    # 3. Deterministic auto-default or explicit chunking strategy
    requested = (payload.chunking_strategy or "auto").strip().lower()
    resolved_strategy = (
        select_auto_chunking_strategy(redacted)
        if requested == "auto"
        else ChunkingStrategy(requested)
    )
    drafts = await chunk_document(
        redacted,
        strategy=resolved_strategy,
        embedding_provider=active_embedder,
        gateway=active_gateway,
        doc_title=clean_title,
        effective_date=payload.effective_date.isoformat(),
    )

    for draft in drafts:
        if "context_prefix" in draft.metadata:
            clean_prefix, _ = redact_text(str(draft.metadata["context_prefix"]))
            draft.metadata["context_prefix"] = clean_prefix
        if "chunk_hash" not in draft.metadata:
            draft.metadata["chunk_hash"] = compute_chunk_hash(draft.text)

    # 4. Near-duplicate detection for new uploads (document_id is None)
    near_duplicate_of: uuid.UUID | None = None
    near_duplicate_overlap: float | None = None
    target_document_id = payload.document_id

    if target_document_id is None and drafts:
        leaf_drafts = [d for d in drafts if not d.is_parent] or drafts
        new_hashes = {str(d.metadata["chunk_hash"]) for d in leaf_drafts}
        near_duplicate_of, near_duplicate_overlap = await _find_near_duplicate(
            session,
            tenant_id=auth.tenant_id,
            new_hashes=new_hashes,
        )
        if near_duplicate_of is not None and payload.auto_version:
            target_document_id = near_duplicate_of

    # 5. Single atomic PostgreSQL transaction: documents + document_versions + chunks + outbox
    supersedes_version_id: uuid.UUID | None = None
    if target_document_id is not None:
        doc = (
            await session.execute(
                select(Document).where(
                    Document.id == target_document_id,
                    Document.tenant_id == auth.tenant_id,
                    Document.is_deleted.is_(False),
                )
            )
        ).scalar_one_or_none()
        if doc is None:
            raise DocumentNotFoundError(f"Document '{target_document_id}' not found")

        prev_versions = list(
            (
                await session.execute(
                    select(DocumentVersion)
                    .where(
                        DocumentVersion.document_id == doc.id,
                        DocumentVersion.tenant_id == auth.tenant_id,
                    )
                    .order_by(DocumentVersion.version_number.desc())
                )
            ).scalars()
        )
        next_version_number = (prev_versions[0].version_number + 1) if prev_versions else 1
        active_prev = next((ver for ver in prev_versions if ver.is_active), None)
        supersedes_version_id = (
            active_prev.id if active_prev else (prev_versions[0].id if prev_versions else None)
        )
        await session.execute(
            update(DocumentVersion)
            .where(
                DocumentVersion.document_id == doc.id,
                DocumentVersion.tenant_id == auth.tenant_id,
                DocumentVersion.is_active.is_(True),
            )
            .values(is_active=False)
        )
        doc.title = clean_title
        doc.doc_type = payload.doc_type
        doc.allowed_roles = normalized_roles
    else:
        doc = Document(
            tenant_id=auth.tenant_id,
            title=clean_title,
            doc_type=payload.doc_type,
            source_uri=payload.source_uri or f"upload://{payload.filename}",
            allowed_roles=normalized_roles,
        )
        session.add(doc)
        await session.flush()
        next_version_number = 1

    raw_pii_counts = redacted.redaction_report.counts_by_type if redacted.redaction_report else {}
    pii_summary = _normalize_pii_summary(raw_pii_counts)

    doc_version = DocumentVersion(
        document_id=doc.id,
        tenant_id=auth.tenant_id,
        version_number=next_version_number,
        effective_date=payload.effective_date,
        content_hash=content_hash,
        chunking_strategy=resolved_strategy.value,
        is_active=True,
        supersedes_version_id=supersedes_version_id,
        pii_redaction_summary=pii_summary,
    )
    session.add(doc_version)
    await session.flush()

    # Persist root/parent chunks first so child chunks link to real UUID parent_chunk_id FKs
    index_to_chunk_id: dict[int, uuid.UUID] = {}
    root_drafts = [d for d in drafts if d.parent_chunk_index is None]
    child_drafts = [d for d in drafts if d.parent_chunk_index is not None]

    root_models: list[tuple[int, Chunk]] = []
    for draft in root_drafts:
        chunk = Chunk(
            document_id=doc.id,
            document_version_id=doc_version.id,
            tenant_id=auth.tenant_id,
            parent_chunk_id=None,
            chunk_index=draft.chunk_index,
            text=draft.text,
            char_start=draft.char_start,
            char_end=draft.char_end,
            page_number=draft.page_number,
            section_path=draft.section_path,
            clause_id=draft.clause_id,
            allowed_roles=normalized_roles,
            effective_date=payload.effective_date,
            metadata_json=dict(draft.metadata),
        )
        session.add(chunk)
        root_models.append((draft.chunk_index, chunk))

    await session.flush()
    for chunk_idx, chunk in root_models:
        index_to_chunk_id[chunk_idx] = chunk.id

    for draft in child_drafts:
        parent_uuid = (
            index_to_chunk_id.get(draft.parent_chunk_index)
            if draft.parent_chunk_index is not None
            else None
        )
        child_chunk = Chunk(
            document_id=doc.id,
            document_version_id=doc_version.id,
            tenant_id=auth.tenant_id,
            parent_chunk_id=parent_uuid,
            chunk_index=draft.chunk_index,
            text=draft.text,
            char_start=draft.char_start,
            char_end=draft.char_end,
            page_number=draft.page_number,
            section_path=draft.section_path,
            clause_id=draft.clause_id,
            allowed_roles=normalized_roles,
            effective_date=payload.effective_date,
            metadata_json=dict(draft.metadata),
        )
        session.add(child_chunk)

    outbox_event = OutboxEvent(
        tenant_id=auth.tenant_id,
        aggregate_type="document_version",
        aggregate_id=doc_version.id,
        event_type="document.ingested",
        idempotency_key=f"ingest:{auth.tenant_id}:{doc_version.id}",
        payload_json={
            "document_id": str(doc.id),
            "document_version_id": str(doc_version.id),
            "version_number": next_version_number,
            "supersedes_version_id": str(supersedes_version_id) if supersedes_version_id else None,
            "doc_type": doc.doc_type,
            "effective_date": payload.effective_date.isoformat(),
            "chunking_strategy": resolved_strategy.value,
            "chunk_count": len(drafts),
        },
        status="pending",
    )
    session.add(outbox_event)

    await write_audit_log(
        session,
        tenant_id=auth.tenant_id,
        actor_id=auth.actor_id,
        actor_type=auth.auth_type,
        action="document.ingested",
        resource_type="document",
        resource_id=str(doc.id),
        outcome="success",
        detail_json={
            "document_version_id": str(doc_version.id),
            "version_number": next_version_number,
            "chunking_strategy": resolved_strategy.value,
            "chunk_count": len(drafts),
            "pii_redactions": sum(pii_summary.values()),
        },
    )

    await session.commit()

    return IngestResult(
        document_id=doc.id,
        document_version_id=doc_version.id,
        version_number=next_version_number,
        chunking_strategy=resolved_strategy.value,
        chunk_count=len(drafts),
        pii_redaction_summary=pii_summary,
        outbox_status="pending",
        deduplicated=False,
        near_duplicate_of=near_duplicate_of,
        near_duplicate_overlap=near_duplicate_overlap,
    )


def _roles_overlap_filter(column: Any, roles: tuple[str, ...]) -> Any:
    return column.overlap(literal(list(roles), type_=ARRAY(Text)))


async def list_authorized_documents(
    session: AsyncSession,
    auth: AuthContext,
    *,
    doc_type: str | None = None,
    limit: int = 25,
    offset: int = 0,
) -> tuple[list[DocumentListItem], int]:
    """List tenant + role authorized non-deleted documents with latest version metadata."""
    if not auth.roles:
        return [], 0

    base_filters = [
        Document.tenant_id == auth.tenant_id,
        Document.is_deleted.is_(False),
        _roles_overlap_filter(Document.allowed_roles, auth.roles),
    ]
    if doc_type:
        base_filters.append(Document.doc_type == doc_type)

    total = int(
        (await session.execute(select(func.count(Document.id)).where(*base_filters))).scalar_one()
    )
    docs = list(
        (
            await session.execute(
                select(Document)
                .where(*base_filters)
                .order_by(Document.updated_at.desc(), Document.id.desc())
                .limit(limit)
                .offset(offset)
            )
        ).scalars()
    )

    items: list[DocumentListItem] = []
    for doc in docs:
        latest_ver = (
            await session.execute(
                select(DocumentVersion)
                .where(
                    DocumentVersion.document_id == doc.id,
                    DocumentVersion.tenant_id == auth.tenant_id,
                )
                .order_by(DocumentVersion.version_number.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        outbox_status = (
            await _latest_outbox_status(
                session,
                tenant_id=auth.tenant_id,
                aggregate_id=latest_ver.id,
            )
            if latest_ver is not None
            else None
        )
        items.append(
            DocumentListItem(
                id=doc.id,
                title=doc.title,
                doc_type=doc.doc_type,
                source_uri=doc.source_uri,
                allowed_roles=list(doc.allowed_roles),
                latest_version_number=latest_ver.version_number if latest_ver else 0,
                latest_effective_date=latest_ver.effective_date if latest_ver else None,
                chunking_strategy=latest_ver.chunking_strategy if latest_ver else None,
                outbox_status=outbox_status,
                created_at=doc.created_at,
                updated_at=doc.updated_at,
            )
        )
    return items, total


async def get_authorized_document(
    session: AsyncSession,
    auth: AuthContext,
    doc_id: uuid.UUID,
) -> DocumentDetail | None:
    """Fetch a single document + versions strictly pre-filtered by tenant_id and allowed_roles."""
    if not auth.roles:
        return None
    doc = (
        await session.execute(
            select(Document).where(
                Document.id == doc_id,
                Document.tenant_id == auth.tenant_id,
                Document.is_deleted.is_(False),
                _roles_overlap_filter(Document.allowed_roles, auth.roles),
            )
        )
    ).scalar_one_or_none()
    if doc is None:
        return None

    versions = list(
        (
            await session.execute(
                select(DocumentVersion)
                .where(
                    DocumentVersion.document_id == doc.id,
                    DocumentVersion.tenant_id == auth.tenant_id,
                )
                .order_by(DocumentVersion.version_number.desc())
            )
        ).scalars()
    )
    outbox_status = (
        await _latest_outbox_status(
            session,
            tenant_id=auth.tenant_id,
            aggregate_id=versions[0].id,
        )
        if versions
        else None
    )
    return DocumentDetail(document=doc, versions=versions, outbox_status=outbox_status)


async def get_authorized_chunk(
    session: AsyncSession,
    auth: AuthContext,
    chunk_id: uuid.UUID,
) -> Chunk | None:
    """Fetch a single chunk strictly pre-filtered by tenant_id and allowed_roles in SQL."""
    if not auth.roles:
        return None
    return (
        await session.execute(
            select(Chunk)
            .join(Document, Document.id == Chunk.document_id)
            .where(
                Chunk.id == chunk_id,
                Chunk.tenant_id == auth.tenant_id,
                Document.is_deleted.is_(False),
                _roles_overlap_filter(Chunk.allowed_roles, auth.roles),
            )
        )
    ).scalar_one_or_none()


async def soft_delete_document(
    session: AsyncSession,
    auth: AuthContext,
    doc_id: uuid.UUID,
) -> bool:
    """Soft-delete a tenant document, deactivate its versions, and enqueue outbox delete."""
    doc = (
        await session.execute(
            select(Document).where(
                Document.id == doc_id,
                Document.tenant_id == auth.tenant_id,
                Document.is_deleted.is_(False),
            )
        )
    ).scalar_one_or_none()
    if doc is None:
        return False

    doc.is_deleted = True
    await session.execute(
        update(DocumentVersion)
        .where(
            DocumentVersion.document_id == doc.id,
            DocumentVersion.tenant_id == auth.tenant_id,
            DocumentVersion.is_active.is_(True),
        )
        .values(is_active=False)
    )
    session.add(
        OutboxEvent(
            tenant_id=auth.tenant_id,
            aggregate_type="document",
            aggregate_id=doc.id,
            event_type="document.deleted",
            idempotency_key=f"delete:{auth.tenant_id}:{doc.id}",
            payload_json={"document_id": str(doc.id)},
            status="pending",
        )
    )
    await write_audit_log(
        session,
        tenant_id=auth.tenant_id,
        actor_id=auth.actor_id,
        actor_type=auth.auth_type,
        action="document.deleted",
        resource_type="document",
        resource_id=str(doc.id),
        outcome="success",
        detail_json={"title": doc.title},
    )
    await session.commit()
    return True
