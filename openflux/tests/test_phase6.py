"""Phase 6: API keys and per-key limits, idle timeout, KeepAlive, drain on shutdown, JSON logs."""

import dataclasses
import io
import json
import logging
import os
import sys

os.environ["OPENFLUX_LOAD_MODELS"] = "0"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from fakes import SILENCE, FakeEngine, audio_for  # noqa: E402
from test_listen import pin_settings  # noqa: E402

import openflux.app as appmod  # noqa: E402
from openflux.auth import ApiKey, KeyStore, hash_key, parse_keys_file, presented_key  # noqa: E402
from openflux.logs import JsonFormatter, request_id_var, setup_logging  # noqa: E402
from openflux.scheduler import Scheduler  # noqa: E402

KEY = "ofx_test_key"


@pytest.fixture
def make_client(monkeypatch, tmp_path):
    started = []

    def make(**overrides):
        eng = FakeEngine(special_tokens=True)
        sch = Scheduler(eng, max_streams=4, max_backlog_seconds=60, idle_wait=0.005)
        sch.start()
        started.append(sch)
        monkeypatch.setattr(appmod.state, "engine", eng)
        monkeypatch.setattr(appmod.state, "scheduler", sch)
        pin_settings(monkeypatch)
        monkeypatch.setattr(appmod, "settings", dataclasses.replace(appmod.settings, **overrides))
        return TestClient(appmod.app)

    yield make
    for s in started:
        s.stop()


def keys_file(tmp_path, limit=None):
    p = tmp_path / "keys.txt"
    p.write_text(f"# test\nalice sha256:{hash_key(KEY)}{'' if limit is None else f' {limit}'}\n", encoding="utf-8")
    return str(p)


def first(ws):
    return json.loads(ws.receive_text())


# ---- auth ------------------------------------------------------------------------------------------
def test_no_keys_means_open(make_client):
    with make_client() as c, c.websocket_connect("/v2/listen") as ws:
        assert first(ws)["type"] == "Connected"


def test_missing_or_wrong_key_is_rejected_before_the_handshake(make_client):
    with make_client(api_keys=frozenset({KEY})) as c:
        for headers in ({}, {"Authorization": "Token nope"}):
            with pytest.raises(WebSocketDisconnect) as e:
                with c.websocket_connect("/v2/listen", headers=headers) as ws:
                    ws.receive_text()
            assert e.value.code == 1008


def test_key_by_header_or_browser_subprotocol(make_client):
    with make_client(api_keys=frozenset({f"sha256:{hash_key(KEY)}"})) as c:
        for scheme in ("Token", "Bearer"):
            with c.websocket_connect("/v2/listen", headers={"Authorization": f"{scheme} {KEY}"}) as ws:
                assert first(ws)["type"] == "Connected"
        with c.websocket_connect("/v2/listen", subprotocols=["token", KEY]) as ws:
            assert ws.accepted_subprotocol == "token"
            assert first(ws)["type"] == "Connected"


def test_per_key_stream_limit(make_client, tmp_path):
    h = {"Authorization": f"Token {KEY}"}
    with make_client(api_keys_file=keys_file(tmp_path, limit=1)) as c:
        with c.websocket_connect("/v2/listen", headers=h) as ws1:
            assert first(ws1)["type"] == "Connected"
            with c.websocket_connect("/v2/listen", headers=h) as ws2:
                m = first(ws2)
                assert m["type"] == "Error" and m["code"] == "TOO_MANY_STREAMS"
        # the first one ended: its slot is free again
        with c.websocket_connect("/v2/listen", headers=h) as ws3:
            assert first(ws3)["type"] == "Connected"


def test_stats_needs_the_key_when_auth_is_on(make_client):
    with make_client(api_keys=frozenset({KEY})) as c:
        assert c.get("/stats").status_code == 401
        assert c.get("/stats", headers={"Authorization": f"Token {KEY}"}).status_code == 200
        assert c.get("/health").status_code == 200 and c.get("/ready").json()["auth"] is True


def test_keys_file_and_header_parsing():
    keys = parse_keys_file([f"bob sha256:{hash_key('x')} 3", "  # comment", ""], default_max=7)
    assert keys == {hash_key("x"): ApiKey("bob", 3)}
    with pytest.raises(ValueError):
        parse_keys_file(["bob plainkey"])
    assert presented_key({"authorization": "Token abc"}, []) == ("abc", None)
    assert presented_key({}, ["token", "abc"]) == ("abc", "token")
    assert presented_key({"authorization": "Basic abc"}, []) == (None, None)
    store = KeyStore({hash_key("x"): ApiKey("bob", 1)})
    k = store.lookup("x")
    assert store.acquire(k) and not store.acquire(k)
    store.release(k)
    assert store.acquire(k) and store.lookup("y") is None


# ---- timeouts ---------------------------------------------------------------------------------------
def test_idle_timeout_and_keepalive(make_client):
    with make_client(idle_timeout_seconds=0.4) as c:
        with c.websocket_connect("/v2/listen") as ws:
            first(ws)
            for _ in range(3):  # KeepAlive keeps it open past the timeout, without a warning
                ws.send_text(json.dumps({"type": "KeepAlive"}))
                import time
                time.sleep(0.2)
            ws.send_bytes(audio_for([SILENCE]))
            m = first(ws)  # then nothing for 0.4 s
            while m["type"] == "TurnInfo":
                m = first(ws)
            assert m["type"] == "Error" and m["code"] == "IDLE_TIMEOUT"


# ---- drain ----------------------------------------------------------------------------------------------
def test_drain_warns_live_sessions_refuses_new_ones_then_closes(make_client):
    with make_client() as c:
        with c.websocket_connect("/v2/listen") as live:
            assert first(live)["type"] == "Connected"
            assert c.portal.call(appmod.begin_drain, 30.0) == 1
            w = first(live)
            assert w["type"] == "Warning" and w["code"] == "SERVER_SHUTTING_DOWN"
            assert c.get("/ready").status_code == 503 and c.get("/ready").json()["draining"] is True
            with c.websocket_connect("/v2/listen") as new:
                m = first(new)
                assert m["type"] == "Error" and m["code"] == "SHUTTING_DOWN"
            live.send_bytes(audio_for([SILENCE]))  # the live one still works
            assert appmod.live_sessions() == 1
            c.portal.call(appmod.close_all_sessions)
            m = first(live)
            while m["type"] == "TurnInfo":
                m = first(live)
            assert m["type"] == "Error" and m["code"] == "SHUTTING_DOWN"
    assert appmod.live_sessions() == 0


# ---- logs -------------------------------------------------------------------------------------------------
def test_json_log_lines_carry_the_request_id():
    buf = io.StringIO()
    h = logging.StreamHandler(buf)
    h.setFormatter(JsonFormatter())
    lg = logging.getLogger("openflux.test6")
    setup_logging("json")
    from openflux.logs import _RequestIdFilter

    h.addFilter(_RequestIdFilter())
    lg.addHandler(h)
    token = request_id_var.set("req-123")
    try:
        lg.info("session ended", extra={"fields": {"turns": 2}})
    finally:
        request_id_var.reset(token)
        lg.removeHandler(h)
    rec = json.loads(buf.getvalue())
    assert rec["msg"] == "session ended" and rec["request_id"] == "req-123" and rec["turns"] == 2
    assert rec["level"] == "INFO" and rec["ts"].endswith("Z")
