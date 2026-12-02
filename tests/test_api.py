"""API AND RBAC gate: 200, 401, 403, 422, and the request/response schema (deck slides 16-17)."""

import pytest

from app.auth_core import create_token
from app.schemas import EXAMPLE
from pipeline.features import FEATURES


# ---------------------------------------------------------------
# 200: valid viewer or admin token + valid features
# ---------------------------------------------------------------
@pytest.mark.parametrize("role", ["viewer", "admin"])
def test_predict_200(client, headers, role):
    r = client.post("/predict", json=EXAMPLE, headers=headers[role])
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == {"prediction"}
    assert isinstance(body["prediction"], float) and body["prediction"] >= 0


def test_prediction_is_sensible(client, headers):
    """Store 44 BEVERAGES on 2017-08-01 sold 10,808 units; the forecast should be the same order."""
    pred = client.post("/predict", json=EXAMPLE, headers=headers["viewer"]).json()["prediction"]
    assert 5_000 < pred < 20_000


# ---------------------------------------------------------------
# 401: missing, malformed, forged or expired token, or a deleted user
# ---------------------------------------------------------------
def test_predict_401_without_token(client):
    r = client.post("/predict", json=EXAMPLE)
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize("token, reason", [
    ("not-a-jwt", "malformed"),
    ("abc.def.ghi", "bad signature"),
])
def test_predict_401_bad_token(client, token, reason):
    r = client.post("/predict", json=EXAMPLE, headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 401
    assert reason in r.json()["detail"]


def test_predict_401_expired_token(client, monkeypatch):
    import app.auth_core as core

    monkeypatch.setattr(core.time, "time", lambda: 1_000_000)   # issued long ago
    token = create_token("test-viewer", "viewer")
    monkeypatch.undo()
    r = client.post("/predict", json=EXAMPLE, headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 401 and "expired" in r.json()["detail"]


def test_predict_401_unknown_user(client):
    token = create_token("ghost", "admin")   # validly signed, but no such user
    r = client.post("/predict", json=EXAMPLE, headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 401 and "no longer exists" in r.json()["detail"]


def test_login_rejects_bad_credentials(client):
    for username, password in (("admin", "wrong"), ("nobody", "whatever")):
        r = client.post("/auth/token", data={"username": username, "password": password})
        assert r.status_code == 401
        assert r.json()["detail"] == "incorrect username or password"   # same message for both


# ---------------------------------------------------------------
# 403: valid identity, role outside the allowlist
# ---------------------------------------------------------------
@pytest.mark.parametrize("role", ["analyst", "ingestor"])
def test_predict_403(client, headers, role):
    r = client.post("/predict", json=EXAMPLE, headers=headers[role])
    assert r.status_code == 403
    assert "allowed roles" in r.json()["detail"]


def test_role_comes_from_user_store_not_token(client):
    """A token claiming 'admin' for an analyst is still treated as analyst."""
    token = create_token("test-analyst", "admin")
    r = client.post("/predict", json=EXAMPLE, headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 403


# ---------------------------------------------------------------
# 422: missing fields, wrong types, out-of-range or unknown values
# ---------------------------------------------------------------
@pytest.mark.parametrize("change", [
    {"sales_lag16": None},             # missing field (removed below)
    {"onpromotion": "lots"},           # wrong type
    {"family": "BOOKS"},               # family outside the model's scope
    {"store_type": "Z"},
    {"day_of_week": 7},                # out of range
    {"is_weekend": 2},
    {"sales_lag21": -5},
    {"sales": 100},                    # unknown field (the target is not an input)
])
def test_predict_422(client, headers, change):
    body = dict(EXAMPLE)
    for key, value in change.items():
        if value is None:
            body.pop(key)
        else:
            body[key] = value
    r = client.post("/predict", json=body, headers=headers["viewer"])
    assert r.status_code == 422, r.text


def test_auth_is_checked_before_the_body(client):
    assert client.post("/predict", json={}).status_code == 401


# ---------------------------------------------------------------
# schema contract
# ---------------------------------------------------------------
def test_request_schema_matches_model_features(client):
    schema = client.get("/openapi.json").json()["components"]["schemas"]["PredictRequest"]
    assert set(schema["properties"]) == set(FEATURES)
    assert set(schema["required"]) == set(FEATURES)
    assert set(EXAMPLE) == set(FEATURES)


def test_response_schema(client):
    schema = client.get("/openapi.json").json()["components"]["schemas"]["PredictResponse"]
    assert schema["properties"]["prediction"]["type"] == "number"


def test_public_endpoints(client):
    assert client.get("/").status_code == 200
    assert client.get("/docs").status_code == 200
    health = client.get("/health")
    assert health.status_code == 200 and health.json()["checks"]["model"]["ok"] is True
    assert health.json()["backend"] == "local"


def test_model_info_requires_allowed_role(client, headers):
    assert client.get("/model").status_code == 401
    assert client.get("/model", headers=headers["analyst"]).status_code == 403
    info = client.get("/model", headers=headers["viewer"]).json()
    assert info["gate"]["passed"] is True
