import uuid
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy.ext.asyncio import AsyncSession

from citegraph.auth.dependencies import (
    AuthContext,
    AuthError,
    error_response,
    require_auth,
    require_roles,
)
from citegraph.auth.service import (
    SESSION_COOKIE_NAME,
    SESSION_TTL_HOURS,
    VALID_ROLES,
    VALID_SCOPES,
    authenticate_user,
    create_api_key,
    create_session,
    list_api_keys,
    list_audit_logs,
    revoke_api_key,
    revoke_session,
    write_audit_log,
)
from citegraph.config import get_settings
from citegraph.db.session import get_db_session

router = APIRouter(prefix="/api/v1", tags=["auth"])


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=1, max_length=256)
    tenant_id: str | None = Field(default=None, min_length=1, max_length=120)


class AuthContextResponse(BaseModel):
    actor_id: str
    tenant_id: str
    roles: list[str]
    scopes: list[str]
    auth_type: str


class LogoutResponse(BaseModel):
    status: str


class CreateApiKeyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=120)
    roles: list[str] = Field(min_length=1)
    scopes: list[str] = Field(min_length=1)

    @field_validator("roles")
    @classmethod
    def validate_roles(cls, value: list[str]) -> list[str]:
        invalid = sorted(set(value) - VALID_ROLES)
        if invalid:
            raise ValueError(f"Unsupported roles: {', '.join(invalid)}")
        return list(dict.fromkeys(value))

    @field_validator("scopes")
    @classmethod
    def validate_scopes(cls, value: list[str]) -> list[str]:
        invalid = sorted(set(value) - VALID_SCOPES)
        if invalid:
            raise ValueError(f"Unsupported scopes: {', '.join(invalid)}")
        return list(dict.fromkeys(value))


class ApiKeyItem(BaseModel):
    id: uuid.UUID
    tenant_id: str
    name: str
    key_prefix: str
    roles: list[str]
    scopes: list[str]
    created_by: uuid.UUID | None
    revoked_at: datetime | None
    created_at: datetime


class ApiKeyCreatedResponse(ApiKeyItem):
    plaintext_key: str


class ApiKeyListResponse(BaseModel):
    items: list[ApiKeyItem]
    next_cursor: str | None = None
    total: int


class RevokeApiKeyResponse(BaseModel):
    id: uuid.UUID
    revoked_at: datetime


class AuditLogItem(BaseModel):
    id: uuid.UUID
    tenant_id: str
    actor_id: str
    actor_type: str
    action: str
    resource_type: str
    resource_id: str
    outcome: str
    detail_json: dict[str, Any]
    created_at: datetime


class AuditLogListResponse(BaseModel):
    items: list[AuditLogItem]
    next_cursor: str | None = None
    total: int


@router.post("/auth/login", response_model=AuthContextResponse)
async def login(
    payload: LoginRequest,
    response: Response,
    db: Annotated[AsyncSession, Depends(get_db_session)],
) -> AuthContextResponse | Response:
    settings = get_settings()
    settings.require_session_secret()

    user, matched_user = await authenticate_user(
        db,
        email=payload.email,
        password=payload.password,
        tenant_id=payload.tenant_id,
    )
    if user is None:
        audit_tenant = (
            matched_user.tenant_id if matched_user is not None else (payload.tenant_id or "unknown")
        )
        await write_audit_log(
            db,
            tenant_id=audit_tenant,
            actor_id=payload.email.strip().lower(),
            actor_type="user",
            action="auth.login_failed",
            resource_type="session",
            resource_id="login",
            outcome="denied",
            detail_json={"reason": "invalid_credentials"},
        )
        await db.commit()
        return error_response(
            status_code=401,
            code="invalid_credentials",
            message="Invalid email or password",
        )

    session_row, raw_token = await create_session(db, user=user)
    await write_audit_log(
        db,
        tenant_id=user.tenant_id,
        actor_id=str(user.id),
        actor_type="user",
        action="auth.login",
        resource_type="session",
        resource_id=str(session_row.id),
        outcome="success",
        detail_json={"email": user.email},
    )
    await db.commit()

    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=raw_token,
        httponly=True,
        samesite="lax",
        secure=settings.cookie_secure,
        path="/",
        max_age=SESSION_TTL_HOURS * 3600,
    )
    return AuthContextResponse(
        actor_id=str(user.id),
        tenant_id=user.tenant_id,
        roles=list(user.roles),
        scopes=[],
        auth_type="session",
    )


@router.post("/auth/logout", response_model=LogoutResponse)
async def logout(
    response: Response,
    auth: Annotated[AuthContext, Depends(require_auth)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
) -> LogoutResponse:
    if auth.auth_type != "session" or auth.session_token is None:
        raise AuthError(
            status_code=401,
            code="unauthenticated",
            message="Active browser session required to logout",
        )
    revoked = await revoke_session(db, raw_token=auth.session_token)
    if revoked is not None:
        await write_audit_log(
            db,
            tenant_id=auth.tenant_id,
            actor_id=auth.actor_id,
            actor_type="user",
            action="auth.logout",
            resource_type="session",
            resource_id=str(revoked.id),
            outcome="success",
        )
        await db.commit()
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return LogoutResponse(status="logged_out")


@router.get("/auth/me", response_model=AuthContextResponse)
async def me(auth: Annotated[AuthContext, Depends(require_auth)]) -> AuthContextResponse:
    return AuthContextResponse(
        actor_id=auth.actor_id,
        tenant_id=auth.tenant_id,
        roles=list(auth.roles),
        scopes=list(auth.scopes),
        auth_type=auth.auth_type,
    )


@router.post("/auth/api-keys", response_model=ApiKeyCreatedResponse, status_code=201)
async def issue_api_key(
    payload: CreateApiKeyRequest,
    auth: Annotated[AuthContext, Depends(require_roles("admin"))],
    db: Annotated[AsyncSession, Depends(get_db_session)],
) -> ApiKeyCreatedResponse:
    created_by: uuid.UUID | None = None
    if auth.auth_type == "session":
        try:
            created_by = uuid.UUID(auth.actor_id)
        except ValueError:
            created_by = None

    api_key, plaintext_key = await create_api_key(
        db,
        tenant_id=auth.tenant_id,
        name=payload.name,
        roles=payload.roles,
        scopes=payload.scopes,
        created_by=created_by,
        actor_id=auth.actor_id,
    )
    await db.commit()
    return ApiKeyCreatedResponse(
        id=api_key.id,
        tenant_id=api_key.tenant_id,
        name=api_key.name,
        key_prefix=api_key.key_prefix,
        roles=list(api_key.roles),
        scopes=list(api_key.scopes),
        created_by=api_key.created_by,
        revoked_at=api_key.revoked_at,
        created_at=api_key.created_at,
        plaintext_key=plaintext_key,
    )


@router.get("/auth/api-keys", response_model=ApiKeyListResponse)
async def get_api_keys(
    auth: Annotated[AuthContext, Depends(require_roles("admin"))],
    db: Annotated[AsyncSession, Depends(get_db_session)],
) -> ApiKeyListResponse:
    rows = await list_api_keys(db, tenant_id=auth.tenant_id)
    items = [
        ApiKeyItem(
            id=row.id,
            tenant_id=row.tenant_id,
            name=row.name,
            key_prefix=row.key_prefix,
            roles=list(row.roles),
            scopes=list(row.scopes),
            created_by=row.created_by,
            revoked_at=row.revoked_at,
            created_at=row.created_at,
        )
        for row in rows
    ]
    return ApiKeyListResponse(items=items, next_cursor=None, total=len(items))


@router.delete("/auth/api-keys/{key_id}", response_model=RevokeApiKeyResponse)
async def delete_api_key(
    key_id: uuid.UUID,
    auth: Annotated[AuthContext, Depends(require_roles("admin"))],
    db: Annotated[AsyncSession, Depends(get_db_session)],
) -> RevokeApiKeyResponse:
    revoked = await revoke_api_key(
        db,
        tenant_id=auth.tenant_id,
        key_id=key_id,
        actor_id=auth.actor_id,
    )
    if revoked is None or revoked.revoked_at is None:
        raise AuthError(
            status_code=404,
            code="not_found",
            message="API key not found",
        )
    await db.commit()
    return RevokeApiKeyResponse(id=revoked.id, revoked_at=revoked.revoked_at)


@router.get("/audit-logs", response_model=AuditLogListResponse)
async def get_audit_logs(
    auth: Annotated[AuthContext, Depends(require_roles("admin", "restricted_auditor"))],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    action: Annotated[str | None, Query(min_length=1, max_length=120)] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
    cursor: Annotated[str | None, Query()] = None,
) -> AuditLogListResponse:
    rows, next_cursor, total = await list_audit_logs(
        db,
        tenant_id=auth.tenant_id,
        action=action,
        limit=limit,
        cursor=cursor,
    )
    items = [
        AuditLogItem(
            id=row.id,
            tenant_id=row.tenant_id,
            actor_id=row.actor_id,
            actor_type=row.actor_type,
            action=row.action,
            resource_type=row.resource_type,
            resource_id=row.resource_id,
            outcome=row.outcome,
            detail_json=dict(row.detail_json),
            created_at=row.created_at,
        )
        for row in rows
    ]
    return AuditLogListResponse(items=items, next_cursor=next_cursor, total=total)
