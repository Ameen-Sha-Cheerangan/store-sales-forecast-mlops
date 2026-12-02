"""
Passwords and JWTs, copied from Day 2 (app/auth.py) so tokens and hashes are identical.

No FastAPI and no user store here, so these functions are easy to unit-test.
"""

import base64
import hashlib
import hmac
import json
import secrets
import time

from app.config import get_settings

ROLES = ["viewer", "analyst", "ingestor", "admin"]
USERNAME_PATTERN = r"^[a-z0-9_.-]{3,32}$"
PBKDF2_ITERATIONS = 200_000


# ---------------------------------------------------------------
# Passwords: never stored, only a salted slow hash
# ---------------------------------------------------------------
def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${b64(salt)}${b64(digest)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, iterations, salt, digest = stored.split("$")
        candidate = hashlib.pbkdf2_hmac("sha256", password.encode(), unb64(salt), int(iterations))
        return hmac.compare_digest(candidate, unb64(digest))
    except ValueError:
        return False


# ---------------------------------------------------------------
# JWT (HS256), written out by hand so every step is visible
# ---------------------------------------------------------------
def b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def sign(message: str) -> str:
    return b64(hmac.new(get_settings().jwt_secret.encode(), message.encode(), hashlib.sha256).digest())


def create_token(username: str, role: str) -> str:
    now = int(time.time())
    header = b64(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    payload = b64(json.dumps({
        "sub": username,
        "role": role,
        "iat": now,
        "exp": now + get_settings().token_ttl_minutes * 60,
    }).encode())
    return f"{header}.{payload}.{sign(f'{header}.{payload}')}"


def decode_token(token: str) -> dict:
    """Return the payload, or raise ValueError if the token is forged, malformed or expired."""
    try:
        header, payload, signature = token.split(".")
    except ValueError:
        raise ValueError("malformed token")
    if not hmac.compare_digest(signature, sign(f"{header}.{payload}")):
        raise ValueError("bad signature")
    try:
        claims = json.loads(unb64(payload))
    except (ValueError, UnicodeDecodeError):
        raise ValueError("malformed payload")
    if claims.get("exp", 0) < time.time():
        raise ValueError("token expired")
    return claims
