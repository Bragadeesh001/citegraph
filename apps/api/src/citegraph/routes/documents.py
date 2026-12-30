import json
import uuid
from datetime import date, datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Form, Query, Response, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from citegraph.auth.dependencies import (
    AuthContext,
    error_response,
    require_auth,
    require_roles,
    require_roles_or_scopes,
)
from citegraph.db.session import get_db_session
from citegraph.ingestion.service import (
    VALID_DOC_TYPES,
    DocumentNotFoundError,
    IngestDocumentInput,
    get_authorized_chunk,
    get_authorized_document,
    ingest_document,
    list_authorized_documents,
    soft_delete_document,
)
from citegraph.ingestion.types import (
    ChunkingStrategy,
    ParserDependencyError,
    UnsupportedDocumentError,
)

router = APIRouter(prefix="/api/v1", tags=["documents"])

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
_VALID_STRATEGIES = frozenset({"auto", *(s.value for s in ChunkingStrategy)})


class IngestDocumentResponse(BaseModel):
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


class DocumentListItemResponse(BaseModel):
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


class DocumentListResponse(BaseModel):
    items: list[DocumentListItemResponse]
    next_cursor: str | None
    total: int


class DocumentVersionResponse(BaseModel):
    id: uuid.UUID
    version_number: int
    effective_date: date
    content_hash: str
    chunking_strategy: str
    is_active: bool
    supersedes_version_id: uuid.UUID | None
    pii_redaction_summary: dict[str, Any]
    created_at: datetime


class DocumentDetailResponse(BaseModel):
    id: uuid.UUID
    title: str
    doc_type: str
    source_uri: str
    allowed_roles: list[str]
    outbox_status: str | None
    created_at: datetime
    updated_at: datetime
    versions: list[DocumentVersionResponse]


class ChunkResponse(BaseModel):
    id: uuid.UUID
    document_id: uuid.UUID
    document_version_id: uuid.UUID
    parent_chunk_id: uuid.UUID | None
    chunk_index: int
    text: str
    char_start: int
    char_end: int
    page_number: int | None
    section_path: str
    clause_id: str | None
    allowed_roles: list[str]
    effective_date: date
    metadata_json: dict[str, Any]


def _parse_roles_json(raw_roles: str) -> list[str] | None:
    try:
        parsed = json.loads(raw_roles)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, list) or not parsed or not all(isinstance(r, str) for r in parsed):
        return None
    return [r.strip() for r in parsed if r.strip()]


@router.post("/documents", response_model=IngestDocumentResponse)
async def upload_document_route(
    file: Annotated[UploadFile, File()],
    title: Annotated[str, Form(min_length=1, max_length=240)],
    doc_type: Annotated[str, Form()],
    effective_date: Annotated[date, Form()],
    allowed_roles: Annotated[str, Form()],
    auth: Annotated[
        AuthContext,
        Depends(require_roles_or_scopes(roles=("admin", "evaluator"), scopes=("docs:write",))),
    ],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    chunking_strategy: Annotated[str, Form()] = "auto",
    document_id: Annotated[uuid.UUID | None, Form()] = None,
    auto_version: Annotated[bool, Form()] = False,
) -> Response:
    if doc_type not in VALID_DOC_TYPES:
        return error_response(
            status_code=422,
            code="validation_error",
            message=f"Invalid doc_type '{doc_type}'",
            details={"allowed_doc_types": sorted(VALID_DOC_TYPES)},
        )

    normalized_strategy = chunking_strategy.strip().lower()
    if normalized_strategy not in _VALID_STRATEGIES:
        return error_response(
            status_code=422,
            code="validation_error",
            message=f"Invalid chunking_strategy '{chunking_strategy}'",
            details={"allowed_strategies": sorted(_VALID_STRATEGIES)},
        )

    parsed_roles = _parse_roles_json(allowed_roles)
    if not parsed_roles:
        return error_response(
            status_code=422,
            code="validation_error",
            message="allowed_roles must be a non-empty JSON string array",
        )

    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        return error_response(
            status_code=422,
            code="validation_error",
            message="Uploaded file exceeds the 15 MB limit",
        )

    try:
        result = await ingest_document(
            db,
            auth,
            IngestDocumentInput(
                content=content,
                filename=file.filename or "upload.bin",
                mime_type=file.content_type,
                title=title,
                doc_type=doc_type,
                effective_date=effective_date,
                allowed_roles=parsed_roles,
                chunking_strategy=normalized_strategy,
                document_id=document_id,
                auto_version=auto_version,
            ),
        )
    except ValueError as exc:
        if isinstance(exc, UnsupportedDocumentError):
            return error_response(
                status_code=415,
                code="unsupported_document",
                message=str(exc),
            )
        return error_response(
            status_code=422,
            code="validation_error",
            message=str(exc),
        )
    except ParserDependencyError as exc:
        return error_response(
            status_code=415,
            code="unsupported_document",
            message=str(exc),
        )
    except DocumentNotFoundError:
        return error_response(
            status_code=404,
            code="not_found",
            message="Target document not found",
        )

    payload = IngestDocumentResponse(
        document_id=result.document_id,
        document_version_id=result.document_version_id,
        version_number=result.version_number,
        chunking_strategy=result.chunking_strategy,
        chunk_count=result.chunk_count,
        pii_redaction_summary=result.pii_redaction_summary,
        outbox_status=result.outbox_status,
        deduplicated=result.deduplicated,
        near_duplicate_of=result.near_duplicate_of,
        near_duplicate_overlap=result.near_duplicate_overlap,
    )
    status_code = 200 if result.deduplicated else 201
    return JSONResponse(status_code=status_code, content=payload.model_dump(mode="json"))


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents_route(
    auth: Annotated[AuthContext, Depends(require_auth)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    doc_type: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
    cursor: Annotated[str | None, Query()] = None,
) -> DocumentListResponse:
    offset = 0
    if cursor is not None and cursor.isdigit():
        offset = int(cursor)

    items, total = await list_authorized_documents(
        db,
        auth,
        doc_type=doc_type,
        limit=limit,
        offset=offset,
    )
    next_offset = offset + len(items)
    next_cursor = str(next_offset) if next_offset < total else None
    return DocumentListResponse(
        items=[
            DocumentListItemResponse(
                id=item.id,
                title=item.title,
                doc_type=item.doc_type,
                source_uri=item.source_uri,
                allowed_roles=item.allowed_roles,
                latest_version_number=item.latest_version_number,
                latest_effective_date=item.latest_effective_date,
                chunking_strategy=item.chunking_strategy,
                outbox_status=item.outbox_status,
                created_at=item.created_at,
                updated_at=item.updated_at,
            )
            for item in items
        ],
        next_cursor=next_cursor,
        total=total,
    )


@router.get("/documents/{doc_id}", response_model=DocumentDetailResponse)
async def get_document_route(
    doc_id: uuid.UUID,
    auth: Annotated[AuthContext, Depends(require_auth)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
) -> DocumentDetailResponse | Response:
    detail = await get_authorized_document(db, auth, doc_id)
    if detail is None:
        return error_response(
            status_code=404,
            code="not_found",
            message="Document not found",
        )
    doc = detail.document
    return DocumentDetailResponse(
        id=doc.id,
        title=doc.title,
        doc_type=doc.doc_type,
        source_uri=doc.source_uri,
        allowed_roles=list(doc.allowed_roles),
        outbox_status=detail.outbox_status,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
        versions=[
            DocumentVersionResponse(
                id=ver.id,
                version_number=ver.version_number,
                effective_date=ver.effective_date,
                content_hash=ver.content_hash,
                chunking_strategy=ver.chunking_strategy,
                is_active=ver.is_active,
                supersedes_version_id=ver.supersedes_version_id,
                pii_redaction_summary=dict(ver.pii_redaction_summary),
                created_at=ver.created_at,
            )
            for ver in detail.versions
        ],
    )


@router.delete("/documents/{doc_id}", status_code=204)
async def delete_document_route(
    doc_id: uuid.UUID,
    auth: Annotated[AuthContext, Depends(require_roles("admin"))],
    db: Annotated[AsyncSession, Depends(get_db_session)],
) -> Response:
    deleted = await soft_delete_document(db, auth, doc_id)
    if not deleted:
        return error_response(
            status_code=404,
            code="not_found",
            message="Document not found",
        )
    return Response(status_code=204)


@router.get("/chunks/{chunk_id}", response_model=ChunkResponse)
async def get_chunk_route(
    chunk_id: uuid.UUID,
    auth: Annotated[AuthContext, Depends(require_auth)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
) -> ChunkResponse | Response:
    chunk = await get_authorized_chunk(db, auth, chunk_id)
    if chunk is None:
        return error_response(
            status_code=404,
            code="not_found",
            message="Chunk not found",
        )
    return ChunkResponse(
        id=chunk.id,
        document_id=chunk.document_id,
        document_version_id=chunk.document_version_id,
        parent_chunk_id=chunk.parent_chunk_id,
        chunk_index=chunk.chunk_index,
        text=chunk.text,
        char_start=chunk.char_start,
        char_end=chunk.char_end,
        page_number=chunk.page_number,
        section_path=chunk.section_path,
        clause_id=chunk.clause_id,
        allowed_roles=list(chunk.allowed_roles),
        effective_date=chunk.effective_date,
        metadata_json=dict(chunk.metadata_json),
    )
