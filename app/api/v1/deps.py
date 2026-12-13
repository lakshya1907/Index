"""Request dependencies: current user, org membership context, RBAC."""
from __future__ import annotations

import uuid

import jwt
from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import ForbiddenError, NotFoundError, UnauthorizedError
from app.core.security import decode_token
from app.db import rls
from app.db.session import get_db
from app.models import Membership, User
from app.models.enums import Role
from app.repositories import user_repo

_bearer = HTTPBearer(auto_error=False)

_ROLE_RANK = {Role.VIEWER: 0, Role.EDITOR: 1, Role.ADMIN: 2, Role.OWNER: 3}


async def get_current_user(
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
    db: AsyncSession = Depends(get_db),
) -> User:
    if creds is None:
        raise UnauthorizedError("Missing bearer token.")
    try:
        claims = decode_token(creds.credentials, expected_type="access")
    except jwt.PyJWTError as exc:
        raise UnauthorizedError("Invalid or expired access token.") from exc
    user = await user_repo.get_user(db, uuid.UUID(claims["sub"]))
    if user is None or not user.is_active:
        raise UnauthorizedError("User no longer active.")
    return user


async def get_org_membership(
    org_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Membership:
    """Tenant-isolation gate: proves the caller belongs to the org in the path."""
    membership = await user_repo.get_membership(db, user.id, org_id)
    if membership is None:
        # 404 (not 403) so we don't leak the existence of other tenants' orgs.
        raise NotFoundError("Organization not found.")
    # From here on the database itself shows this request only this org's rows.
    await rls.scope_to_org(db, org_id)
    return membership


def require_role(minimum: Role):
    async def _dep(membership: Membership = Depends(get_org_membership)) -> Membership:
        if _ROLE_RANK[membership.role] < _ROLE_RANK[minimum]:
            raise ForbiddenError(f"Requires at least '{minimum.value}' role.")
        return membership
    return _dep
