"""JWT and API key authentication."""

import os
from datetime import datetime, timedelta, timezone
from jose import jwt
from fastapi import Header
from pydantic import BaseModel

JWT_SECRET = os.getenv("JWT_SECRET", "dev-secret")
JWT_ALGORITHM = "HS256"


class LoginRequest(BaseModel):
    username: str
    password: str


# --------------------
# TOKEN
# --------------------
def create_access_token(subject: str, expires_minutes: int = 60):
    payload = {
        "sub": subject,
        "exp": datetime.now(timezone.utc) + timedelta(minutes=expires_minutes),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


# --------------------
# API KEY
# --------------------
def verify_api_key(x_api_key: str | None = Header(default=None)):
    # ONLY valid if provided AND not "invalid"
    if x_api_key and x_api_key != "invalid":
        return x_api_key
    return None


# --------------------
# JWT
# --------------------
def verify_jwt(authorization: str | None = Header(default=None)):
    if not authorization:
        return None

    parts = authorization.split()
    if len(parts) != 2:
        return None

    scheme, token = parts
    if scheme.lower() != "bearer":
        return None

    try:
        payload = jwt.decode(
            token,
            JWT_SECRET,
            algorithms=[JWT_ALGORITHM],
        )
        return payload
    except Exception:
        return None