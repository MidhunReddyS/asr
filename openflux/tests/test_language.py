"""Multilingual models: language choice, the per-stream language prompt, and language_hint."""

import json
import os
import sys
from types import SimpleNamespace

os.environ["OPENFLUX_LOAD_MODELS"] = "0"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from fakes import LANG, SILENCE, FakeEngine, audio_for  # noqa: E402

import openflux.app as appmod  # noqa: E402
from openflux.scheduler import Scheduler  # noqa: E402
from openflux.stt.base import resolve_language  # noqa: E402

LANGS = ["auto", "en-US", "en-GB", "hi-IN", "te-IN", "es-US"]


# ---- resolve_language ------------------------------------------------------------------------------
@pytest.mark.parametrize("asked,want", [
    (None, "auto"), ("", "auto"), ("hi-IN", "hi-IN"), ("HI-in", "hi-IN"), ("hi", "hi-IN"), ("te", "te-IN"),
    ("en", "en-US"), ("en-GB", "en-GB"), ("es_US", "es-US"), ("auto", "auto")])
def test_resolve_language(asked, want):
    assert resolve_language(asked, LANGS, "auto") == want


def test_resolve_language_unknown_and_single_language():
    with pytest.raises(ValueError, match="not supported"):
        resolve_language("xx", LANGS, "auto")
    assert resolve_language("hi", [], None) is None  # single-language model: nothing to choose


# ---- the prompt maths (same as NeMo's EncDecRNNTBPEModelWithPrompt.forward, per row) -----------------
def test_per_stream_prompt_matches_nemo_forward():
    torch = pytest.importorskip("torch")
    from openflux.stt.nemo.runner import ModelRunner

    torch.manual_seed(0)
    d, p, t = 16, 8, 5
    kernel = torch.nn.Sequential(torch.nn.Linear(d + p, 2 * d), torch.nn.ReLU(), torch.nn.Linear(2 * d, d))
    fake = SimpleNamespace(model=SimpleNamespace(prompt_kernel=kernel), num_prompts=p)
    enc = torch.randn(3, d, t)  # [B, D, T] as the encoder returns it
    sts = [SimpleNamespace(prompt=i) for i in (2, 5, 2)]
    out = ModelRunner._apply_prompts(fake, enc, sts)

    def nemo_forward(row, idx):  # NeMo: one prompt index for the whole call
        x = row[None].transpose(1, 2)
        prompt = torch.zeros(1, t, p)
        prompt.scatter_(2, torch.tensor([idx]).view(1, 1, 1).expand(-1, t, -1), 1.0)
        return kernel(torch.cat([x, prompt], dim=-1)).transpose(1, 2)[0]

    assert out.shape == enc.shape
    for b, st in enumerate(sts):
        assert torch.allclose(out[b], nemo_forward(enc[b], st.prompt), atol=1e-6)
    assert not torch.allclose(out[0], ModelRunner._apply_prompts(fake, enc[:1], [SimpleNamespace(prompt=5)])[0])


def test_prompt_dictionary_detection():
    pytest.importorskip("torch")
    from openflux.stt.nemo.runner import prompt_dictionary

    plain = SimpleNamespace(cfg={"model_defaults": {}})
    assert prompt_dictionary(plain) == {}
    prompt_model = SimpleNamespace(cfg={"model_defaults": {"prompt_dictionary": {"auto": 101, "hi-IN": 7}}},
                                   concat=True, prompt_kernel=object())
    assert prompt_dictionary(prompt_model) == {"auto": 101, "hi-IN": 7}
    old_nemo = SimpleNamespace(cfg={"model_defaults": {"prompt_dictionary": {"auto": 101}}})
    with pytest.raises(ValueError, match="NeMo"):
        prompt_dictionary(old_nemo)


# ---- /v2/listen language_hint ------------------------------------------------------------------------
def _client(monkeypatch, eng):
    import dataclasses

    sch = Scheduler(eng, max_streams=2, max_backlog_seconds=60, idle_wait=0.005)
    sch.start()
    monkeypatch.setattr(appmod.state, "engine", eng)
    monkeypatch.setattr(appmod.state, "scheduler", sch)
    monkeypatch.setattr(appmod, "settings", dataclasses.replace(
        appmod.settings, default_eot_threshold=0.7, default_eot_timeout_ms=5000, record_dir="", smart_turn=True,
        turn_stop_ms=200, turn_fallback_seconds=3.0, model_eou_confidence=0.6, api_keys=frozenset()))
    return sch


@pytest.fixture
def multi(monkeypatch):
    eng = FakeEngine(special_tokens=True, languages=LANGS, default_language="auto", detected="te-IN")
    sch = _client(monkeypatch, eng)
    with TestClient(appmod.app) as c:
        yield c, eng
    sch.stop()


def _run(client, tokens, query=""):
    msgs = []
    with client.websocket_connect(f"/v2/listen{query}") as ws:
        msgs.append(json.loads(ws.receive_text()))
        ws.send_bytes(audio_for(tokens))
        ws.send_text(json.dumps({"type": "CloseStream"}))
        while True:
            try:
                msgs.append(json.loads(ws.receive_text()))
            except Exception:
                break
    return msgs


def _info(msgs):
    return [m for m in msgs if m["type"] == "TurnInfo"]


def test_language_hint_pins_the_stream_language(multi):
    client, eng = multi
    msgs = _run(client, [5, 6] + [SILENCE] * 3, "?language_hint=hi")
    assert eng.opened_languages[-1] == "hi-IN"
    assert _info(msgs) and all(m["language"] == "hi-IN" for m in _info(msgs))
    assert not any(m["type"] == "Warning" for m in msgs)


def test_no_hint_uses_default_and_reports_detected_language(multi):
    client, eng = multi
    msgs = _run(client, [LANG, 5, 6] + [SILENCE] * 3)
    assert eng.opened_languages[-1] is None  # the adapter's default ("auto")
    assert _info(msgs)[-1]["language"] == "te-IN"


def test_several_hints_mean_auto(multi):
    client, eng = multi
    _run(client, [5] + [SILENCE] * 3, "?language_hint=hi&language_hint=te")
    assert eng.opened_languages[-1] == "auto"


def test_unknown_language_is_rejected(multi):
    client, eng = multi
    with client.websocket_connect("/v2/listen?language_hint=xx") as ws:
        m = json.loads(ws.receive_text())
    assert m["type"] == "Error" and m["code"] == "BAD_REQUEST" and "language_hint" in m["description"]
    assert eng.opened_languages == []


def test_single_language_model_warns_on_hint(monkeypatch):
    eng = FakeEngine(special_tokens=True)
    sch = _client(monkeypatch, eng)
    try:
        with TestClient(appmod.app) as c:
            msgs = _run(c, [5] + [SILENCE] * 3, "?language_hint=hi")
    finally:
        sch.stop()
    assert any(m["type"] == "Warning" and "language_hint" in m["description"] for m in msgs)
    assert eng.opened_languages == [None]
    assert all(m["language"] is None for m in _info(msgs))
