"""Authentication/registration business logic (transactional)."""
from __future__ import annotations

import datetime as _dt
import re
import uuid

import jwt
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import ConflictError, UnauthorizedError
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    verify_password,
)
from app.db import rls
from app.models import Membership, Organization, RefreshToken, User, Workspace
from app.models.enums import Role
from app.repositories import user_repo


def _slugify(name: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "org"
    return f"{base}-{uuid.uuid4().hex[:6]}"


async def _persist_refresh(db: AsyncSession, token: str) -> None:
    claims = decode_token(token, expected_type="refresh")
    exp = _dt.datetime.fromtimestamp(claims["exp"], tz=_dt.timezone.utc)
    db.add(RefreshToken(jti=claims["jti"], user_id=uuid.UUID(claims["sub"]), expires_at=exp))


async def register(db: AsyncSession, *, email: str, password: str, full_name: str | None,
                   organization_name: str) -> tuple[User, str, str]:
    if await user_repo.get_user_by_email(db, email):
        raise ConflictError("An account with this email already exists.")

    user = User(email=email.lower(), hashed_password=hash_password(password), full_name=full_name)
    org = Organization(name=organization_name, slug=_slugify(organization_name))
    db.add_all([user, org])
    await db.flush()
    db.add(Membership(user_id=user.id, organization_id=org.id, role=Role.OWNER))
    await rls.scope_to_org(db, org.id)          # the workspace below is a tenant row
    db.add(Workspace(organization_id=org.id, name="Default", slug="default"))

    access = create_access_token(str(user.id))
    refresh = create_refresh_token(str(user.id))
    await _persist_refresh(db, refresh)
    await db.commit()
    return user, access, refresh


async def authenticate(db: AsyncSession, *, email: str, password: str) -> tuple[User, str, str]:
    user = await user_repo.get_user_by_email(db, email)
    if not user or not verify_password(password, user.hashed_password) or not user.is_active:
        raise UnauthorizedError("Invalid email or password.")
    access = create_access_token(str(user.id))
    refresh = create_refresh_token(str(user.id))
    await _persist_refresh(db, refresh)
    await db.commit()
    return user, access, refresh


async def refresh_tokens(db: AsyncSession, *, refresh_token: str) -> tuple[str, str]:
    try:
        claims = decode_token(refresh_token, expected_type="refresh")
    except jwt.PyJWTError as exc:
        raise UnauthorizedError("Invalid refresh token.") from exc

    res = await db.execute(select(RefreshToken).where(RefreshToken.jti == claims["jti"]))
    record = res.scalar_one_or_none()
    if record is None or record.revoked:
        raise UnauthorizedError("Refresh token has been revoked or is unknown.")

    record.revoked = True  # rotate
    user_id = claims["sub"]
    access = create_access_token(user_id)
    new_refresh = create_refresh_token(user_id)
    await _persist_refresh(db, new_refresh)
    await db.commit()
    return access, new_refresh


async def logout(db: AsyncSession, *, refresh_token: str) -> None:
    try:
        claims = decode_token(refresh_token, expected_type="refresh")
    except jwt.PyJWTError:
        return  # already unusable; nothing to revoke
    res = await db.execute(select(RefreshToken).where(RefreshToken.jti == claims["jti"]))
    record = res.scalar_one_or_none()
    if record:
        record.revoked = True
        await db.commit()
