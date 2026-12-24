import os
from datetime import datetime, timedelta, timezone
from typing import Annotated

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import TypeAdapter

from schemas import LoginRequest, TokenRead


bearer = HTTPBearer(auto_error=False, scheme_name="BearerJWT", bearerFormat="JWT")
password_hasher = PasswordHasher()


def credentials() -> tuple[str, dict[str, str]]:
    key = os.getenv("JWT_SECRET")
    raw_users = os.getenv("API_USERS")
    if not key or not raw_users:
        raise HTTPException(503, "Задайте JWT_SECRET и API_USERS.")
    try:
        users = TypeAdapter(dict[str, str]).validate_json(raw_users)
    except ValueError as exc:
        raise HTTPException(503, "Некорректный формат API_USERS.") from exc
    return key, users


def unauthorized() -> HTTPException:
    return HTTPException(
        401, "Требуется авторизация.", headers={"WWW-Authenticate": "Bearer"}
    )


def current_user(
    token: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> str:
    if token is None:
        raise unauthorized()
    key, users = credentials()
    try:
        payload = jwt.decode(
            token.credentials,
            key,
            algorithms=["HS256"],
            options={"require": ["sub", "exp"]},
        )
    except jwt.InvalidTokenError as exc:
        raise unauthorized() from exc
    user = payload["sub"]
    if not isinstance(user, str) or user not in users:
        raise unauthorized()
    return user


User = Annotated[str, Depends(current_user)]


def issue_token(body: LoginRequest) -> TokenRead:
    """Проверяет логин и пароль по хешам Argon2 в API_USERS."""
    key, users = credentials()
    if body.login not in users:
        raise unauthorized()
    try:
        password_hasher.verify(users[body.login], body.password.get_secret_value())
    except VerifyMismatchError as exc:
        raise unauthorized() from exc
    except (InvalidHashError, VerificationError) as exc:
        raise HTTPException(503, "Проверьте хеш пароля в API_USERS.") from exc

    now = datetime.now(timezone.utc)
    try:
        ttl = timedelta(minutes=int(os.getenv("JWT_TTL_MINUTES", "60")))
        if ttl <= timedelta(0):
            raise ValueError
        expires = now + ttl
    except (ValueError, OverflowError) as exc:
        raise HTTPException(503, "Проверьте JWT_TTL_MINUTES.") from exc
    token = jwt.encode(
        {"sub": body.login, "iat": now, "exp": expires}, key, algorithm="HS256"
    )
    return TokenRead(access_token=token, expires_in=int(ttl.total_seconds()))
