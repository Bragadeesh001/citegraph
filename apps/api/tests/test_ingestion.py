import json
import os
import subprocess
import sys
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np
import pymupdf
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine
from sqlalchemy.pool import NullPool

from citegraph.auth.crypto import hash_password
from citegraph.auth.dependencies import install_auth_error_handlers
from citegraph.config import Settings, get_settings
from citegraph.db.models import (
    ApiKey,
    AuditLog,
    Chunk,
    Document,
    DocumentVersion,
    OutboxEvent,
    Session,
    User,
)
from citegraph.db.session import create_session_factory, get_db_session
from citegraph.embeddings.fastembed_provider import FakeEmbeddingProvider, get_embedding_provider
from citegraph.gateway.fake import FakeGeminiGateway
from citegraph.ingestion.chunkers import chunk_document, select_auto_chunking_strategy
from citegraph.ingestion.parsers import parse_document
from citegraph.ingestion.pii import redact_document
from citegraph.ingestion.types import ChunkingStrategy
from citegraph.main import create_app
from citegraph.routes.auth import router as auth_router
from citegraph.routes.documents import router as documents_router

REPO_ROOT = Path(__file__).resolve().parents[3]
ALEMBIC_INI = REPO_ROOT / "apps" / "api" / "alembic.ini"
_MIGRATED = False


def _ensure_test_db_migrated() -> None:
    global _MIGRATED
    if _MIGRATED:
        return
    env = os.environ.copy()
    env["APP_ENV"] = "test"
    subprocess.run(
        [sys.executable, "-m", "alembic", "-c", str(ALEMBIC_INI), "upgrade", "head"],
        cwd=REPO_ROOT,
        env=env,
        check=True,
    )
    _MIGRATED = True


def _build_test_app(engine: AsyncEngine) -> FastAPI:
    app = create_app()
    install_auth_error_handlers(app)
    app.include_router(auth_router)
    app.include_router(documents_router)

    session_factory = create_session_factory(engine)

    async def override_db() -> AsyncIterator[AsyncSession]:
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db_session] = override_db
    return app


def _make_policy_pdf_with_pii() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((50, 65), "Section 4: Cataract Coverage", fontsize=18, fontname="helv")
    page.insert_text(
        (50, 108),
        "Clause 4.2 covers member Aadhaar 2345 6789 0123 and PAN ABCDE1234F "
        "under policy POL-2026-884120.",
        fontsize=11,
        fontname="helv",
    )

    rows = [
        ["Benefit", "Sub-Limit", "Waiting Period"],
        ["Cataract", "INR 40,000 per eye", "24 months"],
        ["Room Rent", "1% of Sum Insured", "None"],
    ]
    x_cols = [50.0, 200.0, 380.0, 540.0]
    y_rows = [150.0, 180.0, 210.0, 240.0]
    for y in y_rows:
        page.draw_line((x_cols[0], y), (x_cols[-1], y), color=(0, 0, 0), width=1.0)
    for x in x_cols:
        page.draw_line((x, y_rows[0]), (x, y_rows[-1]), color=(0, 0, 0), width=1.0)
    for r_idx, row in enumerate(rows):
        for c_idx, cell in enumerate(row):
            page.insert_text(
                (x_cols[c_idx] + 6, y_rows[r_idx] + 20),
                cell,
                fontsize=10,
                fontname="helv",
            )

    raw = bytes(doc.tobytes())
    doc.close()
    return raw


async def _seed_user_and_login(
    session_factory: object,
    app: FastAPI,
    *,
    tenant_id: str,
    email: str,
    password: str,
    roles: list[str],
) -> tuple[uuid.UUID, str]:
    factory = session_factory
    assert callable(factory)
    async with factory() as db:
        user = User(
            tenant_id=tenant_id,
            email=email,
            password_hash=hash_password(password),
            roles=roles,
        )
        db.add(user)
        await db.commit()
        user_id = user.id

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/auth/login",
            json={"email": email, "password": password, "tenant_id": tenant_id},
        )
        assert resp.status_code == 200, resp.text
        cookie = resp.cookies.get("citegraph_session")
        assert cookie
        return user_id, cookie


async def test_all_six_chunking_strategies_and_exact_offsets() -> None:
    md_bytes = (
        b"# Section 1: Cataract Benefits\n\n"
        b"Cataract surgery reimbursement applies after a 24 month waiting period. "
        b"Cataract hospitalisation claims require pre-authorisation from the insurer.\n\n"
        b"| Benefit | Limit | Waiting |\n"
        b"| --- | --- | --- |\n"
        b"| Cataract | INR 40,000 | 24 months |\n"
        b"| Room Rent | 1% Sum Insured | None |\n\n"
        b"# Section 2: Kubernetes Deployment\n\n"
        b"Kubernetes horizontal pod autoscaling monitors cluster CPU metrics continuously. "
        b"Container readiness probes restart unhealthy worker pods automatically.\n"
    )
    parsed_md = redact_document(
        await parse_document(md_bytes, filename="guide.md", mime_type="text/markdown")
    )
    embedder = FakeEmbeddingProvider()
    gateway = FakeGeminiGateway()

    assert select_auto_chunking_strategy(parsed_md) is ChunkingStrategy.STRUCTURE_AST

    plain_prose = redact_document(
        await parse_document(
            b"First sentence about health claims coverage. Second sentence about waiting rules.",
            filename="notes.txt",
            mime_type="text/plain",
        )
    )
    assert select_auto_chunking_strategy(plain_prose) is ChunkingStrategy.SEMANTIC_EMBEDDING

    pdf_doc = redact_document(
        await parse_document(
            _make_policy_pdf_with_pii(),
            filename="policy.pdf",
            mime_type="application/pdf",
        )
    )
    assert select_auto_chunking_strategy(pdf_doc) is ChunkingStrategy.CONTEXTUAL_RETRIEVAL

    for strategy in ChunkingStrategy:
        drafts = await chunk_document(
            parsed_md,
            strategy=strategy,
            embedding_provider=embedder,
            gateway=gateway,
            doc_title="Star Health Guide",
            effective_date="2026-01-01",
            max_chars=180,
            overlap=30,
        )
        assert drafts, f"No chunks emitted for {strategy}"
        for draft in drafts:
            assert draft.char_end > draft.char_start
            assert parsed_md.canonical_text[draft.char_start : draft.char_end] == draft.text

        if strategy is ChunkingStrategy.STRUCTURE_AST:
            table_chunks = [d for d in drafts if "| Cataract | INR 40,000 | 24 months |" in d.text]
            assert len(table_chunks) == 1
            assert "| Room Rent | 1% Sum Insured | None |" in table_chunks[0].text

        if strategy is ChunkingStrategy.SEMANTIC_EMBEDDING:
            table_chunks = [d for d in drafts if "| Cataract | INR 40,000 | 24 months |" in d.text]
            assert len(table_chunks) == 1
            assert len(drafts) >= 3

        if strategy is ChunkingStrategy.HIERARCHICAL_PARENT_CHILD:
            parents = [d for d in drafts if d.is_parent]
            children = [d for d in drafts if not d.is_parent]
            assert parents and children
            parent_indices = {p.chunk_index for p in parents}
            assert all(c.parent_chunk_index in parent_indices for c in children)

        if strategy is ChunkingStrategy.CONTEXTUAL_RETRIEVAL:
            assert all(bool(d.metadata.get("context_prefix")) for d in drafts)

    py_bytes = (
        b"class PolicyCalculator:\n"
        b"    def room_rent_cap(self, insured: float) -> float:\n"
        b"        return insured * 0.01\n\n"
        b"def check_waiting(months: int) -> bool:\n"
        b"    return months >= 24\n"
    )
    parsed_py = redact_document(
        await parse_document(py_bytes, filename="calc.py", mime_type="text/x-python")
    )
    assert select_auto_chunking_strategy(parsed_py) is ChunkingStrategy.STRUCTURE_AST
    py_chunks = await chunk_document(parsed_py, strategy=ChunkingStrategy.STRUCTURE_AST)
    assert len(py_chunks) >= 3
    for draft in py_chunks:
        assert parsed_py.canonical_text[draft.char_start : draft.char_end] == draft.text


async def test_fake_embedding_provider_model_contract_and_vectors() -> None:
    provider = get_embedding_provider(Settings(embedding_provider="fake"))
    assert provider.dense_model_name == "BAAI/bge-small-en-v1.5"
    assert provider.dense_dimension == 384
    assert provider.dense_distance == "cosine"
    assert provider.colbert_dimension == 128

    texts = [
        "Cataract surgery waiting period is 24 months under Star Health policy.",
        "Cataract surgery cap is INR 40,000 per eye after 24 months waiting period.",
        "Kubernetes pod autoscaling adjusts container replicas based on CPU load.",
    ]
    dense = await provider.embed_dense(texts)
    assert len(dense) == 3
    assert all(len(v) == provider.dense_dimension for v in dense)
    sim_related = float(np.dot(dense[0], dense[1]))
    sim_unrelated = float(np.dot(dense[0], dense[2]))
    assert sim_related > sim_unrelated

    bm25 = await provider.embed_bm25(texts)
    splade = await provider.embed_splade(texts)
    assert len(bm25) == 3 and len(splade) == 3
    assert all(len(sv.indices) == len(sv.values) > 0 for sv in bm25)
    assert all(sv.indices == sorted(sv.indices) for sv in splade)

    colbert = await provider.embed_colbert(texts)
    assert len(colbert) == 3
    assert all(len(tok_vec) == provider.colbert_dimension for doc in colbert for tok_vec in doc)
    assert provider.score_colbert(colbert[0], colbert[1]) > provider.score_colbert(
        colbert[0], colbert[2]
    )

    scores = await provider.rerank(
        "What is the cataract surgery waiting period?",
        [texts[2], texts[0]],
    )
    assert len(scores) == 2
    assert scores[1] > scores[0]


async def test_documents_api_atomic_outbox_dedup_near_duplicate_and_acls() -> None:
    _ensure_test_db_migrated()
    settings = get_settings()
    engine = create_async_engine(settings.active_database_url(), poolclass=NullPool)
    session_factory = create_session_factory(engine)
    app = _build_test_app(engine)

    tenant_a = f"tenant_ing_a_{uuid.uuid4().hex[:8]}"
    tenant_b = f"tenant_ing_b_{uuid.uuid4().hex[:8]}"

    try:
        _, admin_a_cookie = await _seed_user_and_login(
            session_factory,
            app,
            tenant_id=tenant_a,
            email=f"admin_{tenant_a}@citegraph.local",
            password="AdminPassword2026!",
            roles=["admin", "evaluator"],
        )
        _, analyst_a_cookie = await _seed_user_and_login(
            session_factory,
            app,
            tenant_id=tenant_a,
            email=f"analyst_{tenant_a}@citegraph.local",
            password="AnalystPassword2026!",
            roles=["analyst"],
        )
        _, auditor_a_cookie = await _seed_user_and_login(
            session_factory,
            app,
            tenant_id=tenant_a,
            email=f"auditor_{tenant_a}@citegraph.local",
            password="AuditorPassword2026!",
            roles=["restricted_auditor"],
        )
        _, admin_b_cookie = await _seed_user_and_login(
            session_factory,
            app,
            tenant_id=tenant_b,
            email=f"admin_{tenant_b}@citegraph.local",
            password="AdminBPassword2026!",
            roles=["admin"],
        )

        transport = ASGITransport(app=app)
        async with (
            AsyncClient(
                transport=transport,
                base_url="http://test",
                cookies={"citegraph_session": admin_a_cookie},
            ) as admin_a,
            AsyncClient(
                transport=transport,
                base_url="http://test",
                cookies={"citegraph_session": analyst_a_cookie},
            ) as analyst_a,
            AsyncClient(
                transport=transport,
                base_url="http://test",
                cookies={"citegraph_session": auditor_a_cookie},
            ) as auditor_a,
            AsyncClient(
                transport=transport,
                base_url="http://test",
                cookies={"citegraph_session": admin_b_cookie},
            ) as admin_b,
        ):
            # 1. Upload synthetic policy PDF with PII + table (omitted chunking_strategy -> auto)
            pdf_bytes = _make_policy_pdf_with_pii()
            upload_resp = await admin_a.post(
                "/api/v1/documents",
                files={"file": ("star_policy.pdf", pdf_bytes, "application/pdf")},
                data={
                    "title": "Star Health Policy 2026",
                    "doc_type": "policy_pdf",
                    "effective_date": "2026-01-01",
                    "allowed_roles": json.dumps(["admin", "analyst"]),
                },
            )
            assert upload_resp.status_code == 201, upload_resp.text
            body = upload_resp.json()
            assert body["chunking_strategy"] == "contextual_retrieval"
            assert body["version_number"] == 1
            assert body["chunk_count"] >= 1
            assert body["outbox_status"] == "pending"
            assert body["deduplicated"] is False
            assert body["pii_redaction_summary"]["AADHAAR"] == 1
            assert body["pii_redaction_summary"]["PAN"] == 1
            assert body["pii_redaction_summary"]["POLICY_ID"] == 1

            pdf_doc_id = uuid.UUID(body["document_id"])
            pdf_ver_id = uuid.UUID(body["document_version_id"])

            # Verify DB atomicity: zero raw PII, context_prefix populated, pending outbox row
            async with session_factory() as db:
                chunks = list(
                    (
                        await db.execute(
                            select(Chunk).where(Chunk.document_version_id == pdf_ver_id)
                        )
                    ).scalars()
                )
                assert len(chunks) == body["chunk_count"]
                for chunk in chunks:
                    assert "2345 6789 0123" not in chunk.text
                    assert "ABCDE1234F" not in chunk.text
                    assert "POL-2026-884120" not in chunk.text
                    assert chunk.metadata_json.get("context_prefix")

                outbox_rows = list(
                    (
                        await db.execute(
                            select(OutboxEvent).where(OutboxEvent.aggregate_id == pdf_ver_id)
                        )
                    ).scalars()
                )
                assert len(outbox_rows) == 1
                assert outbox_rows[0].status == "pending"
                assert outbox_rows[0].event_type == "document.ingested"

            # 2. Filename-independent exact dedup in same tenant -> HTTP 200, no duplicate rows
            dup_resp = await admin_a.post(
                "/api/v1/documents",
                files={"file": ("RENAMED_copy.pdf", pdf_bytes, "application/pdf")},
                data={
                    "title": "Star Health Policy 2026 Renamed",
                    "doc_type": "policy_pdf",
                    "effective_date": "2026-01-01",
                    "allowed_roles": json.dumps(["admin", "analyst"]),
                },
            )
            assert dup_resp.status_code == 200, dup_resp.text
            dup_body = dup_resp.json()
            assert dup_body["deduplicated"] is True
            assert dup_body["document_id"] == str(pdf_doc_id)
            assert dup_body["document_version_id"] == str(pdf_ver_id)

            async with session_factory() as db:
                ver_count = len(
                    list(
                        (
                            await db.execute(
                                select(DocumentVersion).where(
                                    DocumentVersion.document_id == pdf_doc_id
                                )
                            )
                        ).scalars()
                    )
                )
                assert ver_count == 1

            # Same bytes in tenant_b stay strictly isolated -> HTTP 201
            tenant_b_resp = await admin_b.post(
                "/api/v1/documents",
                files={"file": ("star_policy.pdf", pdf_bytes, "application/pdf")},
                data={
                    "title": "Tenant B Policy",
                    "doc_type": "policy_pdf",
                    "effective_date": "2026-01-01",
                    "allowed_roles": json.dumps(["admin"]),
                },
            )
            assert tenant_b_resp.status_code == 201
            assert tenant_b_resp.json()["deduplicated"] is False
            assert tenant_b_resp.json()["document_id"] != str(pdf_doc_id)

            # 3. Near-duplicate detection (>= 70% chunk overlap) & auto_version=true -> v2
            base_sections = [
                "# Section 1\n\nPolicy eligibility begins on the issuance date.",
                "# Section 2\n\nRoom rent sub-limit is capped at 1 percent of sum insured.",
                "# Section 3\n\nICU charges are capped at 2 percent of sum insured per day.",
                "# Section 4\n\nPre-hospitalisation expenses are covered for 30 days.",
                "# Section 5\n\nCataract waiting period is 24 months for standard plans.",
            ]
            md_v1 = "\n\n".join(base_sections).encode()
            v1_resp = await admin_a.post(
                "/api/v1/documents",
                files={"file": ("handbook_v1.md", md_v1, "text/markdown")},
                data={
                    "title": "Claims Handbook 2025",
                    "doc_type": "runbook_md",
                    "effective_date": "2025-01-01",
                    "allowed_roles": json.dumps(["admin", "analyst"]),
                },
            )
            assert v1_resp.status_code == 201
            v1_body = v1_resp.json()
            assert v1_body["chunking_strategy"] == "structure_ast"
            handbook_doc_id = v1_body["document_id"]
            handbook_v1_id = v1_body["document_version_id"]

            # Modify only Section 5 (4/5 = 80% overlap >= 70%) with auto_version=false
            edited_sections_warn = [
                *base_sections[:4],
                "# Section 5\n\nCataract waiting period is reduced to 12 months in 2026.",
            ]
            warn_resp = await admin_a.post(
                "/api/v1/documents",
                files={
                    "file": (
                        "handbook_draft.md",
                        "\n\n".join(edited_sections_warn).encode(),
                        "text/markdown",
                    )
                },
                data={
                    "title": "Claims Handbook Draft",
                    "doc_type": "runbook_md",
                    "effective_date": "2026-01-01",
                    "allowed_roles": json.dumps(["admin", "analyst"]),
                    "auto_version": "false",
                },
            )
            assert warn_resp.status_code == 201
            warn_body = warn_resp.json()
            assert warn_body["near_duplicate_of"] == handbook_doc_id
            assert warn_body["near_duplicate_overlap"] is not None
            assert warn_body["near_duplicate_overlap"] >= 0.70
            assert warn_body["document_id"] != handbook_doc_id

            # Modify only Section 5 differently with auto_version=true -> links as v2 superseding v1
            edited_sections_auto = [
                *base_sections[:4],
                "# Section 5\n\nCataract waiting period is 18 months for senior members.",
            ]
            auto_ver_resp = await admin_a.post(
                "/api/v1/documents",
                files={
                    "file": (
                        "handbook_2026.md",
                        "\n\n".join(edited_sections_auto).encode(),
                        "text/markdown",
                    )
                },
                data={
                    "title": "Claims Handbook 2026",
                    "doc_type": "runbook_md",
                    "effective_date": "2026-02-01",
                    "allowed_roles": json.dumps(["admin", "analyst"]),
                    "auto_version": "true",
                },
            )
            assert auto_ver_resp.status_code == 201
            auto_body = auto_ver_resp.json()
            assert auto_body["document_id"] in {handbook_doc_id, warn_body["document_id"]}
            assert auto_body["version_number"] == 2
            assert auto_body["near_duplicate_overlap"] >= 0.70

            async with session_factory() as db:
                v2_row = (
                    await db.execute(
                        select(DocumentVersion).where(
                            DocumentVersion.id == uuid.UUID(auto_body["document_version_id"])
                        )
                    )
                ).scalar_one()
                assert v2_row.supersedes_version_id is not None
                superseded = (
                    await db.execute(
                        select(DocumentVersion).where(
                            DocumentVersion.id == v2_row.supersedes_version_id
                        )
                    )
                ).scalar_one()
                assert superseded.is_active is False
                assert handbook_v1_id

            # 4. Hierarchical parent-child persistence check (real parent_chunk_id UUID FKs)
            hier_bytes = md_v1 + b"\n\n# Section 6\n\nAudit-only internal retention schedule."
            hier_resp = await admin_a.post(
                "/api/v1/documents",
                files={"file": ("audit_memo.md", hier_bytes, "text/markdown")},
                data={
                    "title": "Restricted Audit Memo",
                    "doc_type": "internal_memo",
                    "effective_date": "2026-03-01",
                    "chunking_strategy": "hierarchical_parent_child",
                    "allowed_roles": json.dumps(["restricted_auditor"]),
                },
            )
            assert hier_resp.status_code == 201, hier_resp.text
            restricted_doc_id = hier_resp.json()["document_id"]
            restricted_ver_id = uuid.UUID(hier_resp.json()["document_version_id"])

            async with session_factory() as db:
                r_chunks = list(
                    (
                        await db.execute(
                            select(Chunk).where(Chunk.document_version_id == restricted_ver_id)
                        )
                    ).scalars()
                )
                parent_ids = {c.id for c in r_chunks if c.parent_chunk_id is None}
                child_rows = [c for c in r_chunks if c.parent_chunk_id is not None]
                assert parent_ids and child_rows
                assert all(c.parent_chunk_id in parent_ids for c in child_rows)
                sample_restricted_chunk_id = str(child_rows[0].id)

            # 5. ACL enforcement: unauthorized role & cross-tenant -> HTTP 404 (never 403!)
            assert (
                await analyst_a.get(f"/api/v1/documents/{restricted_doc_id}")
            ).status_code == 404
            assert (
                await analyst_a.get(f"/api/v1/chunks/{sample_restricted_chunk_id}")
            ).status_code == 404
            assert (await admin_b.get(f"/api/v1/documents/{restricted_doc_id}")).status_code == 404
            assert (
                await admin_b.get(f"/api/v1/chunks/{sample_restricted_chunk_id}")
            ).status_code == 404

            analyst_list = (await analyst_a.get("/api/v1/documents")).json()
            assert all(item["id"] != restricted_doc_id for item in analyst_list["items"])

            # Authorized restricted_auditor gets HTTP 200 on both document and chunk
            auditor_doc = await auditor_a.get(f"/api/v1/documents/{restricted_doc_id}")
            assert auditor_doc.status_code == 200
            assert auditor_doc.json()["title"] == "Restricted Audit Memo"

            auditor_chunk = await auditor_a.get(f"/api/v1/chunks/{sample_restricted_chunk_id}")
            assert auditor_chunk.status_code == 200
            assert auditor_chunk.json()["parent_chunk_id"] is not None

            # Unsupported MIME type -> HTTP 415
            bad_resp = await admin_a.post(
                "/api/v1/documents",
                files={"file": ("archive.zip", b"PK\x03\x04bad", "application/zip")},
                data={
                    "title": "Bad Zip",
                    "doc_type": "policy_pdf",
                    "effective_date": "2026-01-01",
                    "allowed_roles": json.dumps(["admin"]),
                },
            )
            assert bad_resp.status_code == 415
            assert bad_resp.json()["error"]["code"] == "unsupported_document"

            # Soft-delete enqueues delete outbox event and hides document -> subsequent GET 404
            del_resp = await admin_a.delete(f"/api/v1/documents/{restricted_doc_id}")
            assert del_resp.status_code == 204
            assert (
                await auditor_a.get(f"/api/v1/documents/{restricted_doc_id}")
            ).status_code == 404

            async with session_factory() as db:
                del_outbox = (
                    await db.execute(
                        select(OutboxEvent).where(
                            OutboxEvent.aggregate_id == uuid.UUID(restricted_doc_id),
                            OutboxEvent.event_type == "document.deleted",
                        )
                    )
                ).scalar_one_or_none()
                assert del_outbox is not None
                assert del_outbox.status == "pending"

    finally:
        async with session_factory() as db:
            for tid in (tenant_a, tenant_b):
                await db.execute(delete(OutboxEvent).where(OutboxEvent.tenant_id == tid))
                await db.execute(delete(AuditLog).where(AuditLog.tenant_id == tid))
                await db.execute(delete(Chunk).where(Chunk.tenant_id == tid))
                await db.execute(delete(DocumentVersion).where(DocumentVersion.tenant_id == tid))
                await db.execute(delete(Document).where(Document.tenant_id == tid))
                await db.execute(delete(ApiKey).where(ApiKey.tenant_id == tid))
                await db.execute(delete(Session).where(Session.tenant_id == tid))
                await db.execute(delete(User).where(User.tenant_id == tid))
            await db.commit()
        await engine.dispose()
