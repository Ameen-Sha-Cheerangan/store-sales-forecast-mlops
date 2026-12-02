"""
Authentication (who are you?) + RBAC (what may you do?), following Day 2.

Flow
  1. POST /auth/token with username + password (form fields, OAuth2 style)
  2. password checked against the salted PBKDF2 hash in the user store
  3. server returns a signed JWT:  header.payload.signature
  4. client sends  Authorization: Bearer <token>  on every request
  5. require_roles("viewer", "admin") verifies the signature + expiry, loads the user,
     and allows the request only if the user's role is in the allowlist (else 403)
"""

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm

from app.auth_core import ROLES, create_token, decode_token, verify_password
from app.config import get_settings
from app.users import get_user

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token", auto_error=False)


def unauthorized(detail: str) -> HTTPException:
    return HTTPException(status.HTTP_401_UNAUTHORIZED, detail, headers={"WWW-Authenticate": "Bearer"})


def current_user(token: str | None = Depends(oauth2_scheme)) -> dict:
    """401 unless the request carries a valid token for a user that still exists."""
    if not token:
        raise unauthorized("not authenticated - log in at POST /auth/token")
    try:
        claims = decode_token(token)
    except ValueError as e:
        raise unauthorized(f"invalid token: {e}")
    user = get_user(claims.get("sub", ""))
    if user is None:
        raise unauthorized("user no longer exists")
    # The role comes from the user store, not the token, so a role change or
    # removal takes effect immediately instead of when the token expires.
    return {"username": user["id"], "role": user["role"]}


def require_roles(*allowed: str):
    """Dependency factory: Depends(require_roles("viewer", "admin")) -> 403 for any other role."""
    unknown = set(allowed) - set(ROLES)
    if unknown:
        raise ValueError(f"unknown roles {sorted(unknown)}; valid roles are {ROLES}")

    def check(user: dict = Depends(current_user)) -> dict:
        if user["role"] not in allowed:
            raise HTTPException(
                status.HTTP_403_FORBIDDEN,
                f"role {user['role']!r} cannot do this - allowed roles: {list(allowed)}",
            )
        return user

    return check


router = APIRouter(tags=["auth"])


@router.post("/auth/token")
def login(form: OAuth2PasswordRequestForm = Depends()):
    """Exchange username + password for a bearer token."""
    user = get_user(form.username)
    # same message for unknown user and wrong password: don't reveal which usernames exist
    if user is None or not verify_password(form.password, user["password_hash"]):
        raise unauthorized("incorrect username or password")
    return {
        "access_token": create_token(user["id"], user["role"]),
        "token_type": "bearer",
        "expires_in": get_settings().token_ttl_minutes * 60,
        "role": user["role"],
    }


@router.get("/auth/me")
def me(user: dict = Depends(current_user)):
    return {**user, "can_predict": user["role"] in get_settings().predict_roles}
