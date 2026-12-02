"""
Settings for the prediction API.

Every value comes from an environment variable (or a local .env file). Relative paths
are resolved against the "day 3" folder, so the API works from any working directory.
Secrets (JWT_SECRET, passwords, Azure keys) are never baked into the Docker image:
pass them at run time.

BACKEND picks where things live:
  azure (default)  users in Cosmos DB (the same `users` container as Day 2), the model
                   downloaded from Azure Blob Storage at startup, every prediction logged
                   to Cosmos DB. The defaults point at the local emulators (Azurite +
                   Cosmos DB emulator) from Day 2's docker-compose.yml.
  local            users in users.json, the model from models/, no prediction log.
                   Used by the tests, CI and anywhere without Azure.
"""

import os
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

try:  # optional: load .env if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEV_JWT_SECRET = "dev-only-change-me"
BACKENDS = ("azure", "local")

# Well-known, public emulator credentials (NOT secrets) - same as Day 2.
AZURITE_CONNECTION_STRING = (
    "DefaultEndpointsProtocol=http;"
    "AccountName=devstoreaccount1;"
    "AccountKey=Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/K1SZFPTOtr/KBHBeksoGMGw==;"
    "BlobEndpoint=http://127.0.0.1:10000/devstoreaccount1;"
)
COSMOS_EMULATOR_KEY = (
    "C2y6yDjf5/R+ob0N8A7Cgv30VRDJIWEHLM+4QDU5DE2nQ9nDuVTqobD4b8mGGyPMbIZnqyMsEcaGQy67XIw/Jw=="
)


def _path(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else PROJECT_ROOT / p


@dataclass(frozen=True)
class Settings:
    backend: str
    # Model artifact: local files (BACKEND=local, and what train.py writes)
    model_path: Path
    metrics_path: Path
    # Model artifact: Blob Storage (BACKEND=azure)
    storage_connection_string: str
    blob_bronze_container: str
    blob_silver_container: str
    blob_gold_container: str
    blob_models_container: str
    lake_dir: Path             # BACKEND=local: folder holding bronze/silver/gold
    model_name: str            # blob prefix: <model_name>/<version>/model.joblib
    model_version: str         # "latest" or a specific version
    model_cache_dir: Path      # where the downloaded artifact is kept
    # Cosmos DB (BACKEND=azure)
    cosmos_endpoint: str
    cosmos_key: str
    cosmos_database: str
    cosmos_users_container: str
    cosmos_predictions_container: str
    # Auth / RBAC (same scheme as Day 2)
    users_file: Path
    jwt_secret: str
    token_ttl_minutes: int
    bootstrap_admin_username: str
    bootstrap_admin_password: str
    # Roles allowed to call POST /predict (an allowlist, not a minimum rank)
    predict_roles: tuple[str, ...]

    @property
    def azure(self) -> bool:
        return self.backend == "azure"


@lru_cache
def get_settings() -> Settings:
    env = os.getenv
    backend = env("BACKEND", "azure").strip().lower()
    if backend not in BACKENDS:
        raise ValueError(f"BACKEND must be one of {BACKENDS}, got {backend!r}")
    return Settings(
        backend=backend,
        model_path=_path(env("MODEL_PATH", "models/model.joblib")),
        metrics_path=_path(env("METRICS_PATH", "models/metrics.json")),
        storage_connection_string=env("AZURE_STORAGE_CONNECTION_STRING", AZURITE_CONNECTION_STRING),
        # Medallion layers: the same container names as Day 2.
        blob_bronze_container=env("BLOB_BRONZE_CONTAINER", "bronze"),
        blob_silver_container=env("BLOB_SILVER_CONTAINER", "silver"),
        blob_gold_container=env("BLOB_GOLD_CONTAINER", "gold"),
        blob_models_container=env("BLOB_MODELS_CONTAINER", "models"),
        lake_dir=_path(env("LAKE_DIR", "data/lake")),
        model_name=env("MODEL_NAME", "store-sales"),
        model_version=env("MODEL_VERSION", "latest"),
        model_cache_dir=Path(env("MODEL_CACHE_DIR", str(Path(tempfile.gettempdir()) / "store-sales-model"))),
        cosmos_endpoint=env("COSMOS_ENDPOINT", "http://localhost:8081"),
        cosmos_key=env("COSMOS_KEY", COSMOS_EMULATOR_KEY),
        # Same database and users container as Day 2, so Day 2 users can log in here too.
        cosmos_database=env("COSMOS_DATABASE", "day2_lab"),
        cosmos_users_container=env("COSMOS_USERS_CONTAINER", "users"),
        cosmos_predictions_container=env("COSMOS_PREDICTIONS_CONTAINER", "predictions"),
        users_file=_path(env("USERS_FILE", "users.json")),
        # Dev-only defaults, same as Day 2. Set real values for anything shared.
        jwt_secret=env("JWT_SECRET", DEV_JWT_SECRET),
        token_ttl_minutes=int(env("TOKEN_TTL_MINUTES", "60")),
        bootstrap_admin_username=env("BOOTSTRAP_ADMIN_USERNAME", "admin"),
        bootstrap_admin_password=env("BOOTSTRAP_ADMIN_PASSWORD", "admin123"),
        predict_roles=tuple(r.strip() for r in env("PREDICT_ROLES", "viewer,admin").split(",") if r.strip()),
    )
