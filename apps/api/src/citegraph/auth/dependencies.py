import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from citegraph.auth.service import SESSION_COOKIE_NAME, resolve_api_key, resolve_session
from citegraph.db.session import get_db_session


@dataclass(frozen=True, slots=True)
class AuthContext:
    actor_id: str
    tenant_id: str
    roles: tuple[str, ...]
    scopes: tuple[str, ...]
    auth_type: Literal["session", "api_key"]
    session_token: str | None = None


class AuthError(Exception):
    def __init__(
        self,
        *,
        status_code: int,
        code: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details


def error_response(
    *,
    status_code: int,
    code: str,
    message: str,
    request_id: str | None = None,
    details: dict[str, Any] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": code,
                "message": message,
                "request_id": request_id or str(uuid.uuid4()),
                "details": details,
            }
        },
    )


def install_auth_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AuthError)
    async def handle_auth_error(request: Request, exc: AuthError) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        return error_response(
            status_code=exc.status_code,
            code=exc.code,
            message=exc.message,
            request_id=request_id if isinstance(request_id, str) else None,
            details=exc.details,
        )


async def require_auth(
    request: Request,
    db: Annotated[AsyncSession, Depends(get_db_session)],
) -> AuthContext:
    raw_api_key = request.headers.get("X-API-Key")
    if raw_api_key is not None:
        api_key = await resolve_api_key(db, raw_key=raw_api_key.strip())
        if api_key is None:
            raise AuthError(
                status_code=401,
                code="unauthenticated",
                message="Invalid or revoked API key",
            )
        return AuthContext(
            actor_id=f"api_key:{api_key.id}",
            tenant_id=api_key.tenant_id,
            roles=tuple(api_key.roles),
            scopes=tuple(api_key.scopes),
            auth_type="api_key",
        )

    raw_cookie = request.cookies.get(SESSION_COOKIE_NAME)
    if raw_cookie:
        resolved = await resolve_session(db, raw_token=raw_cookie)
        if resolved is None:
            raise AuthError(
                status_code=401,
                code="unauthenticated",
                message="Invalid or expired session",
            )
        _, user = resolved
        return AuthContext(
            actor_id=str(user.id),
            tenant_id=user.tenant_id,
            roles=tuple(user.roles),
            scopes=(),
            auth_type="session",
            session_token=raw_cookie,
        )

    raise AuthError(
        status_code=401,
        code="unauthenticated",
        message="Authentication required",
    )


def require_roles(*allowed_roles: str) -> Callable[[AuthContext], AuthContext]:
    allowed = frozenset(allowed_roles)

    def _dependency(auth: Annotated[AuthContext, Depends(require_auth)]) -> AuthContext:
        if not allowed.intersection(auth.roles):
            raise AuthError(
                status_code=403,
                code="forbidden_role",
                message="Caller lacks required role for this operation",
                details={"required_roles": sorted(allowed)},
            )
        return auth

    return _dependency


def require_scopes(*required_scopes: str) -> Callable[[AuthContext], AuthContext]:
    required = frozenset(required_scopes)

    def _dependency(auth: Annotated[AuthContext, Depends(require_auth)]) -> AuthContext:
        if not required.issubset(set(auth.scopes)):
            raise AuthError(
                status_code=403,
                code="forbidden_scope",
                message="API key lacks required scope for this operation",
                details={"required_scopes": sorted(required)},
            )
        return auth

    return _dependency


def require_roles_or_scopes(
    *,
    roles: tuple[str, ...] = (),
    scopes: tuple[str, ...] = (),
) -> Callable[[AuthContext], AuthContext]:
    allowed_roles = frozenset(roles)
    required_scopes = frozenset(scopes)

    def _dependency(auth: Annotated[AuthContext, Depends(require_auth)]) -> AuthContext:
        has_role = bool(allowed_roles and allowed_roles.intersection(auth.roles))
        has_scope = bool(required_scopes and required_scopes.issubset(set(auth.scopes)))
        if not (has_role or has_scope):
            raise AuthError(
                status_code=403,
                code="forbidden_role",
                message="Caller lacks required role or scope for this operation",
            )
        return auth

    return _dependency
