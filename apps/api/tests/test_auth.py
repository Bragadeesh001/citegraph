import os
import subprocess
import sys
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine
from sqlalchemy.pool import NullPool

from citegraph.auth.crypto import (
    generate_api_key,
    hash_password,
    hash_token,
    verify_password,
)
from citegraph.auth.dependencies import (
    AuthContext,
    install_auth_error_handlers,
    require_scopes,
)
from citegraph.config import get_settings
from citegraph.db.models import ApiKey, AuditLog, Session, User
from citegraph.db.session import create_session_factory, get_db_session
from citegraph.main import create_app
from citegraph.routes.auth import router as auth_router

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

    session_factory = create_session_factory(engine)

    async def override_db() -> AsyncIterator[AsyncSession]:
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db_session] = override_db

    @app.get("/api/v1/test-a2a")
    async def test_a2a(
        auth: Annotated[AuthContext, Depends(require_scopes("a2a:query"))],
    ) -> dict[str, str]:
        return {"actor_id": auth.actor_id, "tenant_id": auth.tenant_id}

    @app.get("/api/v1/test-mcp-eval")
    async def test_mcp_eval(
        auth: Annotated[AuthContext, Depends(require_scopes("mcp:eval"))],
    ) -> dict[str, str]:
        return {"actor_id": auth.actor_id}

    return app


def test_scrypt_and_token_crypto_primitives() -> None:
    digest_a = hash_password("CiteGraphSecret2026!")
    digest_b = hash_password("CiteGraphSecret2026!")
    assert digest_a != digest_b
    assert digest_a.startswith("scrypt$16384$8$1$")
    assert verify_password("CiteGraphSecret2026!", digest_a) is True
    assert verify_password("WrongPassword!", digest_a) is False
    assert verify_password("CiteGraphSecret2026!", "malformed-hash") is False

    raw_key, prefix = generate_api_key()
    assert raw_key.startswith("cg_live_")
    assert raw_key.startswith(prefix)
    assert hash_token(raw_key) == hash_token(raw_key)
    assert hash_token(raw_key) != raw_key


async def test_login_cookie_flags_hashed_session_and_logout_revocation() -> None:
    get_settings.cache_clear()
    _ensure_test_db_migrated()
    engine = create_async_engine(get_settings().active_database_url(), poolclass=NullPool)
    session_factory = create_session_factory(engine)
    tenant_id = f"tenant_auth_{uuid.uuid4().hex[:8]}"
    email = f"admin-{uuid.uuid4().hex[:8]}@citegraph.local"
    password = "CiteGraphLogin2026!"

    try:
        async with session_factory() as db:
            user = User(
                tenant_id=tenant_id,
                email=email,
                password_hash=hash_password(password),
                roles=["admin", "analyst"],
            )
            db.add(user)
            await db.commit()
            user_id = str(user.id)

        app = _build_test_app(engine)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            login_resp = await client.post(
                "/api/v1/auth/login",
                json={"email": email, "password": password, "tenant_id": tenant_id},
            )
            assert login_resp.status_code == 200
            body = login_resp.json()
            assert body["actor_id"] == user_id
            assert body["tenant_id"] == tenant_id
            assert body["roles"] == ["admin", "analyst"]
            assert body["auth_type"] == "session"

            set_cookie_header = login_resp.headers.get("set-cookie", "")
            assert "citegraph_session=" in set_cookie_header
            assert "HttpOnly" in set_cookie_header
            assert "SameSite=lax" in set_cookie_header

            raw_cookie = login_resp.cookies.get("citegraph_session")
            assert raw_cookie is not None

            async with session_factory() as db:
                row = (
                    await db.execute(select(Session).where(Session.tenant_id == tenant_id))
                ).scalar_one()
                assert row.token_hash == hash_token(raw_cookie)
                assert row.token_hash != raw_cookie
                assert row.revoked_at is None

            me_resp = await client.get("/api/v1/auth/me")
            assert me_resp.status_code == 200
            assert me_resp.json()["actor_id"] == user_id

            logout_resp = await client.post("/api/v1/auth/logout")
            assert logout_resp.status_code == 200
            assert logout_resp.json() == {"status": "logged_out"}

            # Replay the revoked cookie explicitly to confirm immediate HTTP 401
            async with AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://test",
                cookies={"citegraph_session": raw_cookie},
            ) as replay_client:
                revoked_resp = await replay_client.get("/api/v1/auth/me")
            assert revoked_resp.status_code == 401
            assert revoked_resp.json()["error"]["code"] == "unauthenticated"
    finally:
        async with session_factory() as db:
            await db.execute(delete(AuditLog).where(AuditLog.tenant_id == tenant_id))
            await db.execute(delete(Session).where(Session.tenant_id == tenant_id))
            await db.execute(delete(User).where(User.tenant_id == tenant_id))
            await db.commit()
        await engine.dispose()
        get_settings.cache_clear()


async def test_login_failure_returns_401_and_writes_audit_logs() -> None:
    get_settings.cache_clear()
    _ensure_test_db_migrated()
    engine = create_async_engine(get_settings().active_database_url(), poolclass=NullPool)
    session_factory = create_session_factory(engine)
    tenant_id = f"tenant_fail_{uuid.uuid4().hex[:8]}"
    email = f"user-{uuid.uuid4().hex[:8]}@citegraph.local"
    unknown_email = f"ghost-{uuid.uuid4().hex[:8]}@citegraph.local"

    try:
        async with session_factory() as db:
            db.add(
                User(
                    tenant_id=tenant_id,
                    email=email,
                    password_hash=hash_password("CorrectPass2026!"),
                    roles=["analyst"],
                )
            )
            await db.commit()

        app = _build_test_app(engine)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            wrong_pw = await client.post(
                "/api/v1/auth/login",
                json={"email": email, "password": "WrongPassword!", "tenant_id": tenant_id},
            )
            assert wrong_pw.status_code == 401
            assert wrong_pw.json()["error"]["code"] == "invalid_credentials"
            assert wrong_pw.json()["error"]["message"] == "Invalid email or password"

            unknown_resp = await client.post(
                "/api/v1/auth/login",
                json={
                    "email": unknown_email,
                    "password": "AnyPassword!",
                    "tenant_id": tenant_id,
                },
            )
            assert unknown_resp.status_code == 401
            assert unknown_resp.json()["error"]["code"] == "invalid_credentials"
            assert unknown_resp.json()["error"]["message"] == "Invalid email or password"

        async with session_factory() as db:
            logs = list(
                (
                    await db.execute(
                        select(AuditLog).where(
                            AuditLog.tenant_id == tenant_id,
                            AuditLog.action == "auth.login_failed",
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert len(logs) == 2
            assert {log.actor_id for log in logs} == {email, unknown_email}
            assert all(log.outcome == "denied" for log in logs)
    finally:
        async with session_factory() as db:
            await db.execute(delete(AuditLog).where(AuditLog.tenant_id == tenant_id))
            await db.execute(delete(User).where(User.tenant_id == tenant_id))
            await db.commit()
        await engine.dispose()
        get_settings.cache_clear()


async def test_api_key_lifecycle_rbac_scopes_revocation_and_tenant_isolation() -> None:
    get_settings.cache_clear()
    _ensure_test_db_migrated()
    engine = create_async_engine(get_settings().active_database_url(), poolclass=NullPool)
    session_factory = create_session_factory(engine)
    tenant_a = f"tenant_a_{uuid.uuid4().hex[:8]}"
    tenant_b = f"tenant_b_{uuid.uuid4().hex[:8]}"

    admin_a_email = f"admin-a-{uuid.uuid4().hex[:8]}@citegraph.local"
    analyst_a_email = f"analyst-a-{uuid.uuid4().hex[:8]}@citegraph.local"
    auditor_a_email = f"auditor-a-{uuid.uuid4().hex[:8]}@citegraph.local"
    admin_b_email = f"admin-b-{uuid.uuid4().hex[:8]}@citegraph.local"
    password = "CiteGraphKeyTest2026!"

    try:
        async with session_factory() as db:
            db.add_all(
                [
                    User(
                        tenant_id=tenant_a,
                        email=admin_a_email,
                        password_hash=hash_password(password),
                        roles=["admin"],
                    ),
                    User(
                        tenant_id=tenant_a,
                        email=analyst_a_email,
                        password_hash=hash_password(password),
                        roles=["analyst"],
                    ),
                    User(
                        tenant_id=tenant_a,
                        email=auditor_a_email,
                        password_hash=hash_password(password),
                        roles=["restricted_auditor"],
                    ),
                    User(
                        tenant_id=tenant_b,
                        email=admin_b_email,
                        password_hash=hash_password(password),
                        roles=["admin"],
                    ),
                ]
            )
            await db.commit()

        app = _build_test_app(engine)

        # Analyst cannot create API keys or view audit logs
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            r = await client.post(
                "/api/v1/auth/login",
                json={"email": analyst_a_email, "password": password, "tenant_id": tenant_a},
            )
            assert r.status_code == 200
            forbidden_key = await client.post(
                "/api/v1/auth/api-keys",
                json={"name": "Nope", "roles": ["service_agent"], "scopes": ["a2a:query"]},
            )
            assert forbidden_key.status_code == 403
            assert forbidden_key.json()["error"]["code"] == "forbidden_role"

            forbidden_audit = await client.get("/api/v1/audit-logs")
            assert forbidden_audit.status_code == 403

        # Admin A creates scoped API key
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as admin_a_client:
            r = await admin_a_client.post(
                "/api/v1/auth/login",
                json={"email": admin_a_email, "password": password, "tenant_id": tenant_a},
            )
            assert r.status_code == 200

            create_resp = await admin_a_client.post(
                "/api/v1/auth/api-keys",
                json={
                    "name": "ClaimLine Agent",
                    "roles": ["service_agent"],
                    "scopes": ["a2a:query"],
                },
            )
            assert create_resp.status_code == 201
            created = create_resp.json()
            plaintext_key = created["plaintext_key"]
            key_id = created["id"]
            assert plaintext_key.startswith("cg_live_")
            assert created["scopes"] == ["a2a:query"]

            # Confirm DB persisted only SHA-256 hash
            async with session_factory() as db:
                db_key = await db.get(ApiKey, uuid.UUID(key_id))
                assert db_key is not None
                assert db_key.key_hash == hash_token(plaintext_key)
                assert db_key.key_hash != plaintext_key
                assert db_key.scopes == ["a2a:query"]

            # List endpoint never leaks plaintext_key or key_hash
            list_resp = await admin_a_client.get("/api/v1/auth/api-keys")
            assert list_resp.status_code == 200
            assert list_resp.json()["total"] == 1
            item = list_resp.json()["items"][0]
            assert "plaintext_key" not in item
            assert "key_hash" not in item

            # API key enforces scopes on protected endpoints
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as key_client:
                headers = {"X-API-Key": plaintext_key}
                me_key = await key_client.get("/api/v1/auth/me", headers=headers)
                assert me_key.status_code == 200
                assert me_key.json()["auth_type"] == "api_key"
                assert me_key.json()["tenant_id"] == tenant_a
                assert me_key.json()["scopes"] == ["a2a:query"]

                ok_scope = await key_client.get("/api/v1/test-a2a", headers=headers)
                assert ok_scope.status_code == 200

                missing_scope = await key_client.get("/api/v1/test-mcp-eval", headers=headers)
                assert missing_scope.status_code == 403
                assert missing_scope.json()["error"]["code"] == "forbidden_scope"

            # Tenant B admin cannot see or revoke Tenant A's key or audit logs
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as admin_b_client:
                r_b = await admin_b_client.post(
                    "/api/v1/auth/login",
                    json={"email": admin_b_email, "password": password, "tenant_id": tenant_b},
                )
                assert r_b.status_code == 200
                b_keys = await admin_b_client.get("/api/v1/auth/api-keys")
                assert b_keys.status_code == 200
                assert b_keys.json()["total"] == 0

                cross_revoke = await admin_b_client.delete(f"/api/v1/auth/api-keys/{key_id}")
                assert cross_revoke.status_code == 404

            # Admin A revokes key; revoked X-API-Key immediately returns HTTP 401
            revoke_resp = await admin_a_client.delete(f"/api/v1/auth/api-keys/{key_id}")
            assert revoke_resp.status_code == 200
            assert revoke_resp.json()["revoked_at"] is not None

            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as key_client:
                revoked_me = await key_client.get(
                    "/api/v1/auth/me",
                    headers={"X-API-Key": plaintext_key},
                )
                assert revoked_me.status_code == 401
                assert revoked_me.json()["error"]["code"] == "unauthenticated"

        # Restricted auditor can read own tenant's audit logs and sees key lifecycle events
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as auditor_client:
            r_aud = await auditor_client.post(
                "/api/v1/auth/login",
                json={"email": auditor_a_email, "password": password, "tenant_id": tenant_a},
            )
            assert r_aud.status_code == 200
            audit_resp = await auditor_client.get("/api/v1/audit-logs")
            assert audit_resp.status_code == 200
            actions = {entry["action"] for entry in audit_resp.json()["items"]}
            assert "api_key.created" in actions
            assert "api_key.revoked" in actions
            assert all(entry["tenant_id"] == tenant_a for entry in audit_resp.json()["items"])
    finally:
        async with session_factory() as db:
            for tid in (tenant_a, tenant_b):
                await db.execute(delete(AuditLog).where(AuditLog.tenant_id == tid))
                await db.execute(delete(ApiKey).where(ApiKey.tenant_id == tid))
                await db.execute(delete(Session).where(Session.tenant_id == tid))
                await db.execute(delete(User).where(User.tenant_id == tid))
            await db.commit()
        await engine.dispose()
        get_settings.cache_clear()
