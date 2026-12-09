import os

os.environ["OPENFLUX_LOAD_MODELS"] = "0"

from fastapi.testclient import TestClient  # noqa: E402

from openflux.app import app  # noqa: E402


def test_health_and_not_ready_without_models():
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        r = client.get("/ready")
        assert r.status_code == 503
        assert r.json()["ready"] is False
