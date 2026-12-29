import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from citegraph.auth.crypto import (
    generate_api_key,
    generate_session_token,
    hash_password,
    hash_token,
    verify_password,
)
from citegraph.db.models import ApiKey, AuditLog, Session, User

SESSION_COOKIE_NAME = "citegraph_session"
SESSION_TTL_HOURS = 24

VALID_ROLES = frozenset(
    {
        "admin",
        "evaluator",
        "analyst",
        "restricted_auditor",
        "service_agent",
    }
)
VALID_SCOPES = frozenset(
    {
        "a2a:query",
        "mcp:read",
        "mcp:eval",
        "docs:write",
    }
)

_DUMMY_PASSWORD_HASH = hash_password("citegraph-timing-guard-placeholder")


async def write_audit_log(
    db: AsyncSession,
    *,
    tenant_id: str,
    actor_id: str,
    actor_type: str,
    action: str,
    resource_type: str,
    resource_id: str,
    outcome: str,
    detail_json: dict[str, Any] | None = None,
) -> AuditLog:
    row = AuditLog(
        tenant_id=tenant_id,
        actor_id=actor_id,
        actor_type=actor_type,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        outcome=outcome,
        detail_json=detail_json or {},
    )
    db.add(row)
    await db.flush()
    return row


async def find_user_by_email(
    db: AsyncSession,
    *,
    email: str,
    tenant_id: str | None = None,
) -> User | None:
    normalized_email = email.strip().lower()
    stmt = select(User).where(func.lower(User.email) == normalized_email)
    if tenant_id is not None:
        stmt = stmt.where(User.tenant_id == tenant_id)
    result = await db.execute(stmt.limit(1))
    return result.scalar_one_or_none()


async def authenticate_user(
    db: AsyncSession,
    *,
    email: str,
    password: str,
    tenant_id: str | None = None,
) -> tuple[User | None, User | None]:
    user = await find_user_by_email(db, email=email, tenant_id=tenant_id)
    if user is None or not user.is_active:
        verify_password(password, _DUMMY_PASSWORD_HASH)
        return None, user
    if not verify_password(password, user.password_hash):
        return None, user
    return user, user


async def create_session(
    db: AsyncSession,
    *,
    user: User,
    ttl_hours: int = SESSION_TTL_HOURS,
) -> tuple[Session, str]:
    raw_token = generate_session_token()
    now = datetime.now(UTC)
    session_row = Session(
        user_id=user.id,
        tenant_id=user.tenant_id,
        token_hash=hash_token(raw_token),
        expires_at=now + timedelta(hours=ttl_hours),
    )
    db.add(session_row)
    await db.flush()
    return session_row, raw_token


async def resolve_session(
    db: AsyncSession,
    *,
    raw_token: str,
) -> tuple[Session, User] | None:
    now = datetime.now(UTC)
    token_digest = hash_token(raw_token)
    stmt = (
        select(Session, User)
        .join(User, User.id == Session.user_id)
        .where(
            Session.token_hash == token_digest,
            Session.revoked_at.is_(None),
            Session.expires_at > now,
            User.is_active.is_(True),
        )
        .limit(1)
    )
    result = await db.execute(stmt)
    row = result.first()
    if row is None:
        return None
    return row[0], row[1]


async def revoke_session(db: AsyncSession, *, raw_token: str) -> Session | None:
    token_digest = hash_token(raw_token)
    stmt = (
        select(Session)
        .where(Session.token_hash == token_digest, Session.revoked_at.is_(None))
        .limit(1)
    )
    result = await db.execute(stmt)
    session_row = result.scalar_one_or_none()
    if session_row is None:
        return None
    session_row.revoked_at = datetime.now(UTC)
    await db.flush()
    return session_row


async def create_api_key(
    db: AsyncSession,
    *,
    tenant_id: str,
    name: str,
    roles: list[str],
    scopes: list[str],
    created_by: uuid.UUID | None,
    actor_id: str,
) -> tuple[ApiKey, str]:
    raw_key, key_prefix = generate_api_key()
    api_key = ApiKey(
        tenant_id=tenant_id,
        name=name,
        key_prefix=key_prefix,
        key_hash=hash_token(raw_key),
        roles=roles,
        scopes=scopes,
        created_by=created_by,
    )
    db.add(api_key)
    await db.flush()
    await write_audit_log(
        db,
        tenant_id=tenant_id,
        actor_id=actor_id,
        actor_type="user",
        action="api_key.created",
        resource_type="api_key",
        resource_id=str(api_key.id),
        outcome="success",
        detail_json={"name": name, "key_prefix": key_prefix, "roles": roles, "scopes": scopes},
    )
    return api_key, raw_key


async def resolve_api_key(db: AsyncSession, *, raw_key: str) -> ApiKey | None:
    key_digest = hash_token(raw_key)
    stmt = select(ApiKey).where(ApiKey.key_hash == key_digest, ApiKey.revoked_at.is_(None)).limit(1)
    result = await db.execute(stmt)
    return result.scalar_one_or_none()


async def list_api_keys(db: AsyncSession, *, tenant_id: str) -> list[ApiKey]:
    stmt = select(ApiKey).where(ApiKey.tenant_id == tenant_id).order_by(ApiKey.created_at.desc())
    result = await db.execute(stmt)
    return list(result.scalars().all())


async def revoke_api_key(
    db: AsyncSession,
    *,
    tenant_id: str,
    key_id: uuid.UUID,
    actor_id: str,
) -> ApiKey | None:
    stmt = select(ApiKey).where(ApiKey.id == key_id, ApiKey.tenant_id == tenant_id).limit(1)
    result = await db.execute(stmt)
    api_key = result.scalar_one_or_none()
    if api_key is None:
        return None
    if api_key.revoked_at is None:
        api_key.revoked_at = datetime.now(UTC)
        await db.flush()
        await write_audit_log(
            db,
            tenant_id=tenant_id,
            actor_id=actor_id,
            actor_type="user",
            action="api_key.revoked",
            resource_type="api_key",
            resource_id=str(api_key.id),
            outcome="success",
            detail_json={"key_prefix": api_key.key_prefix},
        )
    return api_key


def _parse_audit_cursor(cursor: str) -> tuple[datetime, uuid.UUID] | None:
    parts = cursor.split("|", 1)
    if len(parts) != 2:
        return None
    try:
        return datetime.fromisoformat(parts[0]), uuid.UUID(parts[1])
    except ValueError:
        return None


def _encode_audit_cursor(row: AuditLog) -> str:
    return f"{row.created_at.isoformat()}|{row.id}"


async def list_audit_logs(
    db: AsyncSession,
    *,
    tenant_id: str,
    action: str | None = None,
    limit: int = 25,
    cursor: str | None = None,
) -> tuple[list[AuditLog], str | None, int]:
    base_filters = [AuditLog.tenant_id == tenant_id]
    if action:
        base_filters.append(AuditLog.action == action)

    total_stmt = select(func.count()).select_from(AuditLog).where(*base_filters)
    total = int((await db.scalar(total_stmt)) or 0)

    query_filters = list(base_filters)
    if cursor is not None:
        parsed = _parse_audit_cursor(cursor)
        if parsed is not None:
            cursor_created_at, cursor_id = parsed
            query_filters.append(
                or_(
                    AuditLog.created_at < cursor_created_at,
                    and_(
                        AuditLog.created_at == cursor_created_at,
                        AuditLog.id < cursor_id,
                    ),
                )
            )

    stmt = (
        select(AuditLog)
        .where(*query_filters)
        .order_by(AuditLog.created_at.desc(), AuditLog.id.desc())
        .limit(limit + 1)
    )
    rows = list((await db.execute(stmt)).scalars().all())
    next_cursor: str | None = None
    if len(rows) > limit:
        rows = rows[:limit]
        next_cursor = _encode_audit_cursor(rows[-1])
    return rows, next_cursor, total
