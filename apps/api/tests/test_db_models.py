import os
import subprocess
import sys
import uuid
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from sqlalchemy import delete, func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from citegraph.config import get_settings
from citegraph.db.models import (
    Chunk,
    Conversation,
    Document,
    DocumentVersion,
    OutboxEvent,
    QueryRun,
)
from citegraph.db.session import create_session_factory

REPO_ROOT = Path(__file__).resolve().parents[3]
ALEMBIC_INI = REPO_ROOT / "apps" / "api" / "alembic.ini"

EXPECTED_CORE_TABLES = {
    "users",
    "sessions",
    "api_keys",
    "documents",
    "document_versions",
    "chunks",
    "outbox_events",
    "conversations",
    "query_runs",
    "query_steps",
    "citations",
    "eval_runs",
    "eval_results",
    "audit_logs",
}


def _upgrade_test_database() -> None:
    env = os.environ.copy()
    env["APP_ENV"] = "test"
    subprocess.run(
        [sys.executable, "-m", "alembic", "-c", str(ALEMBIC_INI), "upgrade", "head"],
        cwd=REPO_ROOT,
        env=env,
        check=True,
    )


async def test_migrations_create_all_14_core_tables_and_roundtrip_models() -> None:
    get_settings.cache_clear()
    settings = get_settings()
    assert settings.app_env == "test"
    test_url = settings.active_database_url()
    dev_url = settings.require_database()
    assert test_url != dev_url

    _upgrade_test_database()

    dev_engine = create_async_engine(dev_url, poolclass=NullPool)
    test_engine = create_async_engine(test_url, poolclass=NullPool)
    tenant_id = f"tenant_test_{uuid.uuid4().hex[:8]}"

    try:
        async with dev_engine.connect() as dev_conn:
            dev_before = await dev_conn.scalar(select(func.count()).select_from(Document))

        async with test_engine.connect() as conn:
            rows = await conn.execute(
                text(
                    "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"
                )
            )
            found_tables = {row[0] for row in rows.fetchall()}
        assert EXPECTED_CORE_TABLES.issubset(found_tables)

        session_factory = create_session_factory(test_engine)
        async with session_factory() as session:
            doc = Document(
                tenant_id=tenant_id,
                title="Policy Wording 2026",
                doc_type="policy_pdf",
                source_uri="upload://policy-2026.pdf",
                allowed_roles=["admin", "analyst"],
            )
            session.add(doc)
            await session.flush()

            version = DocumentVersion(
                document_id=doc.id,
                tenant_id=tenant_id,
                version_number=1,
                effective_date=date(2026, 1, 1),
                content_hash=f"sha256:{uuid.uuid4().hex}",
                chunking_strategy="contextual_retrieval",
                pii_redaction_summary={"AADHAAR": 1},
            )
            session.add(version)
            await session.flush()

            chunk = Chunk(
                document_id=doc.id,
                document_version_id=version.id,
                tenant_id=tenant_id,
                chunk_index=0,
                text="Room rent is capped at 1% of sum insured per day.",
                char_start=0,
                char_end=48,
                page_number=1,
                section_path="Section 4 > Sub-Limits",
                clause_id="4.1",
                allowed_roles=["admin", "analyst"],
                effective_date=date(2026, 1, 1),
                metadata_json={"context_prefix": "Policy Wording 2026"},
            )
            session.add(chunk)

            event = OutboxEvent(
                tenant_id=tenant_id,
                aggregate_type="document_version",
                aggregate_id=version.id,
                event_type="document.ingested",
                idempotency_key=f"ingest:{version.id}",
                payload_json={"document_version_id": str(version.id)},
            )
            session.add(event)

            conversation = Conversation(
                tenant_id=tenant_id,
                actor_id="user-1",
                title="Room rent check",
                session_defaults_json={"top_k": 5},
            )
            session.add(conversation)
            await session.flush()

            query_run = QueryRun(
                tenant_id=tenant_id,
                actor_id="user-1",
                conversation_id=conversation.id,
                channel="workbench",
                question="What is the room rent cap?",
                standalone_question="What is the room rent cap?",
                route_strategy="hybrid",
                status="answered",
                answer="Room rent is capped at 1% of sum insured per day.",
                latency_ms=420,
                tokens_in=250,
                tokens_out=32,
                cost_usd=Decimal("0.000450"),
            )
            session.add(query_run)
            await session.commit()

            loaded_chunk = await session.get(Chunk, chunk.id)
            loaded_event = await session.get(OutboxEvent, event.id)
            loaded_run = await session.get(QueryRun, query_run.id)
            assert loaded_chunk is not None
            assert loaded_chunk.document_version_id == version.id
            assert loaded_event is not None
            assert loaded_event.status == "pending"
            assert loaded_run is not None
            assert loaded_run.conversation_id == conversation.id

            await session.execute(delete(QueryRun).where(QueryRun.tenant_id == tenant_id))
            await session.execute(delete(Conversation).where(Conversation.tenant_id == tenant_id))
            await session.execute(delete(OutboxEvent).where(OutboxEvent.tenant_id == tenant_id))
            await session.execute(delete(Document).where(Document.tenant_id == tenant_id))
            await session.commit()

        async with dev_engine.connect() as dev_conn:
            dev_after = await dev_conn.scalar(select(func.count()).select_from(Document))
            dev_tenant_rows = await dev_conn.scalar(
                select(func.count()).select_from(Document).where(Document.tenant_id == tenant_id)
            )
        assert dev_after == dev_before
        assert dev_tenant_rows == 0
    finally:
        await dev_engine.dispose()
        await test_engine.dispose()
        get_settings.cache_clear()


async def test_duplicate_document_version_number_raises_unique_violation() -> None:
    get_settings.cache_clear()
    settings = get_settings()
    _upgrade_test_database()

    test_engine = create_async_engine(settings.active_database_url(), poolclass=NullPool)
    tenant_id = f"tenant_uniq_{uuid.uuid4().hex[:8]}"

    try:
        session_factory = create_session_factory(test_engine)
        async with session_factory() as session:
            doc = Document(
                tenant_id=tenant_id,
                title="Duplicate Test Doc",
                doc_type="policy_pdf",
                source_uri="upload://dup.pdf",
                allowed_roles=["admin"],
            )
            session.add(doc)
            await session.flush()

            v1 = DocumentVersion(
                document_id=doc.id,
                tenant_id=tenant_id,
                version_number=1,
                effective_date=date(2026, 1, 1),
                content_hash=f"hash-a-{uuid.uuid4().hex}",
                chunking_strategy="fixed",
            )
            session.add(v1)
            await session.commit()

            v1_dup = DocumentVersion(
                document_id=doc.id,
                tenant_id=tenant_id,
                version_number=1,
                effective_date=date(2026, 2, 1),
                content_hash=f"hash-b-{uuid.uuid4().hex}",
                chunking_strategy="fixed",
            )
            session.add(v1_dup)
            with pytest.raises(IntegrityError):
                await session.commit()
            await session.rollback()

            await session.execute(delete(Document).where(Document.tenant_id == tenant_id))
            await session.commit()
    finally:
        await test_engine.dispose()
        get_settings.cache_clear()
