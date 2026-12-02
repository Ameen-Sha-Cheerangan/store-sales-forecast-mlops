"""Shared Azure Blob Storage and Cosmos DB clients (created once, reused). Same approach as Day 2."""

from functools import lru_cache

from azure.core.exceptions import ResourceExistsError
from azure.cosmos import ContainerProxy, CosmosClient, DatabaseProxy, PartitionKey
from azure.storage.blob import BlobServiceClient, ContainerClient

from app.config import get_settings


# ---------------------------------------------------------------
# Blob Storage
# ---------------------------------------------------------------
@lru_cache
def blob_service() -> BlobServiceClient:
    # fewer retries + short connect timeout: an unreachable account fails in seconds, not minutes
    return BlobServiceClient.from_connection_string(
        get_settings().storage_connection_string, retry_total=3, connection_timeout=5
    )


@lru_cache
def blob_container(name: str) -> ContainerClient:
    container = blob_service().get_container_client(name)
    try:
        container.create_container()
    except ResourceExistsError:
        pass
    return container


def store_container() -> ContainerClient:
    """The single Blob container: raw/<batch>/ landing files and models/<version>/ registry."""
    return blob_container(get_settings().blob_container)


# ---------------------------------------------------------------
# Cosmos DB
# ---------------------------------------------------------------
@lru_cache
def cosmos_client() -> CosmosClient:
    s = get_settings()
    # endpoint discovery off: the emulator only answers on the address we give it
    return CosmosClient(s.cosmos_endpoint, credential=s.cosmos_key, enable_endpoint_discovery=False,
                        retry_total=3, connection_timeout=5)


@lru_cache
def cosmos_database() -> DatabaseProxy:
    return cosmos_client().create_database_if_not_exists(id=get_settings().cosmos_database)


@lru_cache
def cosmos_container(name: str, partition_key_path: str) -> ContainerProxy:
    return cosmos_database().create_container_if_not_exists(
        id=name, partition_key=PartitionKey(path=partition_key_path)
    )


def users() -> ContainerProxy:
    """Same container and partition key as Day 2: one document per user, id = username."""
    return cosmos_container(get_settings().cosmos_users_container, "/id")


def predictions() -> ContainerProxy:
    """One document per /predict call, partitioned by the user who made it."""
    return cosmos_container(get_settings().cosmos_predictions_container, "/username")


def layer(name: str) -> ContainerProxy:
    """Medallion layer container in Cosmos DB: bronze, silver or gold. Partition key /pk."""
    s = get_settings()
    cid = {"bronze": s.cosmos_bronze_container, "silver": s.cosmos_silver_container,
           "gold": s.cosmos_gold_container}[name]
    return cosmos_container(cid, "/pk")


def pipeline_jobs() -> ContainerProxy:
    """One document per pipeline job started through the API (status, params, result)."""
    return cosmos_container(get_settings().cosmos_jobs_container, "/id")


def reset_clients() -> None:
    """Forget cached clients (used by tests that switch settings)."""
    for f in (blob_service, blob_container, cosmos_client, cosmos_database, cosmos_container):
        f.cache_clear()
