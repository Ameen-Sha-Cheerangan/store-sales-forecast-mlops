"""
One-shot start-up step for the Docker Compose stack (`init` service).

1. Waits until Azurite (Blob) and the Cosmos DB emulator answer. Cosmos can take a minute.
2. If the Blob model registry is empty, publishes the model baked into the image
   (models/model.joblib + metrics.json), so the API can start before the pipeline has run.

    python -m app.stack_init            # inside the compose network; exits 0 when ready
"""

import sys
import time

from app.config import PROJECT_ROOT, get_settings

WAIT_SECONDS = 300


def wait_for(name: str, check, timeout: float = WAIT_SECONDS) -> None:
    start, last_error = time.monotonic(), ""
    while time.monotonic() - start < timeout:
        try:
            check()
            print(f"{name}: ready ({time.monotonic() - start:.0f}s)", flush=True)
            return
        except Exception as e:  # emulator still starting: connection refused, 503, ...
            last_error = str(e).splitlines()[0] if str(e) else type(e).__name__
            time.sleep(3)
    raise TimeoutError(f"{name} not ready after {timeout:.0f}s: {last_error}")


def main() -> int:
    s = get_settings()
    if not s.azure:
        print("BACKEND is not azure: nothing to wait for")
        return 0
    from app import registry
    from app.azure_clients import cosmos_database, store_container

    print(f"waiting for Blob ({s.storage_connection_string.split('BlobEndpoint=')[-1].split(';')[0]}) "
          f"and Cosmos ({s.cosmos_endpoint}) ...", flush=True)
    wait_for("blob", lambda: store_container().get_container_properties())
    wait_for("cosmos", lambda: cosmos_database().read())

    try:
        print(f"model registry: version {registry.resolve_version('latest')} is published")
    except FileNotFoundError:
        pointer = registry.upload(PROJECT_ROOT / "models")
        print(f"model registry was empty: published the bundled model {pointer['version']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
