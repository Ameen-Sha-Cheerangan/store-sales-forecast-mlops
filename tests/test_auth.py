"""Unit tests for passwords, tokens and role decisions (no app, no network)."""

import base64
import json
import time

import pytest

from app.auth import require_roles
from app.auth_core import create_token, decode_token, hash_password, verify_password


def test_password_hash_roundtrip():
    stored = hash_password("correct horse")
    assert stored.startswith("pbkdf2_sha256$")
    assert "correct horse" not in stored
    assert verify_password("correct horse", stored)
    assert not verify_password("wrong", stored)
    assert hash_password("same") != hash_password("same")  # random salt


def test_token_roundtrip_and_tamper():
    token = create_token("alice", "viewer")
    assert decode_token(token)["role"] == "viewer"

    header, payload, sig = token.split(".")
    claims = json.loads(base64.urlsafe_b64decode(payload + "=="))
    claims["role"] = "admin"  # attacker promotes themselves...
    forged = base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=").decode()
    with pytest.raises(ValueError, match="bad signature"):  # ...but can't re-sign
        decode_token(f"{header}.{forged}.{sig}")

    with pytest.raises(ValueError, match="malformed"):
        decode_token("not-a-jwt")


def test_token_expiry(monkeypatch):
    token = create_token("alice", "viewer")
    monkeypatch.setattr(time, "time", lambda: 10**12)  # far future
    with pytest.raises(ValueError, match="expired"):
        decode_token(token)


@pytest.mark.parametrize("role, allowed", [("viewer", True), ("admin", True),
                                           ("analyst", False), ("ingestor", False)])
def test_role_allowlist(role, allowed):
    from fastapi import HTTPException

    check = require_roles("viewer", "admin")
    user = {"username": "u", "role": role}
    if allowed:
        assert check(user) == user
    else:
        with pytest.raises(HTTPException) as e:
            check(user)
        assert e.value.status_code == 403


def test_unknown_role_in_allowlist_is_a_config_error():
    with pytest.raises(ValueError, match="unknown roles"):
        require_roles("viewer", "superuser")
