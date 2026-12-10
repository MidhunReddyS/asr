import os
import sys

os.environ.setdefault("OPENVOX_LOAD_MODELS", "0")
os.environ.setdefault("OPENVOX_LOG_FORMAT", "text")
os.environ.setdefault("OPENVOX_DEFAULT_OUTPUT_FORMAT", "pcm_24000")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402

from openvox.scheduler import Scheduler  # noqa: E402
from openvox.tts.tone import ToneTTS  # noqa: E402


@pytest.fixture
def client():
    """The app with the tone adapter attached (no model download)."""
    from fastapi.testclient import TestClient

    import openvox.app as app_module
    from openvox.auth import KeyStore

    with TestClient(app_module.app) as c:
        sch = Scheduler(ToneTTS(), workers=2, max_streams=32)
        sch.start()
        app_module.svc.attach(sch.tts, sch)
        app_module.svc.keys = KeyStore({})
        app_module.svc.draining = False
        yield c
        sch.stop()
        app_module.svc.scheduler = None
