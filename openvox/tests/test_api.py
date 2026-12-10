import base64
import json

import pytest

from openvox.auth import KeyStore, hash_key, ApiKey

V = "tone_high"


def _ws_collect(ws, until_final=True, limit=200):
    msgs = []
    for _ in range(limit):
        m = json.loads(ws.receive_text())
        msgs.append(m)
        if m.get("isFinal") is True and until_final:
            break
    return msgs


def _chars(msgs):
    return "".join("".join(m["alignment"]["chars"]) for m in msgs if m.get("alignment"))


# ---- discovery / ops --------------------------------------------------------------------------------
def test_voices_models_ready(client):
    r = client.get("/v1/voices")
    assert r.status_code == 200
    assert {v["voice_id"] for v in r.json()["voices"]} == {"tone_high", "tone_low"}
    assert client.get("/v1/voices/tone_low").json()["labels"]["gender"] == "male"
    assert client.get("/v1/voices/nope").status_code == 404
    assert client.get("/v1/models").json()[0]["model_id"] == "openvox_tone"
    assert client.get("/ready").status_code == 200
    assert client.get("/stats").json()["ready"] is True


# ---- HTTP -----------------------------------------------------------------------------------------------
def test_http_convert_and_stream(client):
    body = {"text": "Hello there. How are you?", "model_id": "eleven_flash_v2_5"}
    r = client.post(f"/v1/text-to-speech/{V}?output_format=pcm_16000", json=body)
    assert r.status_code == 200 and r.headers["content-type"] == "audio/pcm"
    assert len(r.content) > 16000  # > 0.5 s of 16 kHz s16
    with client.stream("POST", f"/v1/text-to-speech/{V}/stream?output_format=ulaw_8000", json=body) as s:
        data = b"".join(s.iter_bytes())
    assert s.status_code == 200 and abs(len(data) - len(r.content) / 4) < 400  # same audio, 8 kHz 1 byte
    mp3 = client.post(f"/v1/text-to-speech/{V}", json=body)  # default format of the test env: pcm_24000
    assert mp3.status_code == 200
    r = client.post(f"/v1/text-to-speech/{V}?output_format=mp3_44100_128", json=body)
    assert r.headers["content-type"] == "audio/mpeg" and len(r.content) > 1000


def test_http_with_timestamps(client):
    text = "Hello there. How are you?"
    r = client.post(f"/v1/text-to-speech/{V}/with-timestamps?output_format=pcm_24000", json={"text": text})
    j = r.json()
    a = j["alignment"]
    assert "".join(a["characters"]).strip() == text
    audio_s = len(base64.b64decode(j["audio_base64"])) / 2 / 24000
    assert a["character_end_times_seconds"][-1] == pytest.approx(audio_s, abs=0.01)
    with client.stream("POST", f"/v1/text-to-speech/{V}/stream/with-timestamps?output_format=pcm_24000",
                       json={"text": text}) as s:
        lines = [json.loads(x) for x in s.iter_lines() if x]
    starts = [ln["alignment"]["character_start_times_seconds"][0] for ln in lines if ln["alignment"]]
    assert starts == sorted(starts) and starts[-1] > 0.5  # times are absolute across the request


def test_http_errors(client):
    assert client.post("/v1/text-to-speech/nope", json={"text": "hi"}).json()["detail"]["status"] == "voice_not_found"
    assert client.post(f"/v1/text-to-speech/{V}?output_format=pcm_1", json={"text": "hi"}).status_code == 400
    assert client.post(f"/v1/text-to-speech/{V}", json={"text": "  "}).status_code == 400
    r = client.post(f"/v1/text-to-speech/{V}/with-timestamps", json={"text": "__fail__ now"})
    assert r.status_code == 500


# ---- WebSocket stream-input --------------------------------------------------------------------------
def test_stream_input_llm_tokens(client):
    url = f"/v1/text-to-speech/{V}/stream-input?model_id=x&output_format=pcm_24000&auto_mode=true"
    with client.websocket_connect(url) as ws:
        ws.send_text(json.dumps({"text": " ", "voice_settings": {"speed": 1.2}}))
        text = "Hi! Thanks for calling. Your order ships on Monday."
        for i in range(0, len(text), 4):
            ws.send_text(json.dumps({"text": text[i:i + 4]}))
        ws.send_text(json.dumps({"text": ""}))
        msgs = _ws_collect(ws)
    assert msgs[-1] == {"isFinal": True}
    audio = [m for m in msgs if m.get("audio")]
    assert audio and all("contextId" not in m for m in audio)
    assert " ".join(_chars(msgs).split()) == text
    for m in audio:  # alignment spans exactly the message's audio
        a = m["alignment"]
        if a:
            n = len(base64.b64decode(m["audio"])) / 2 / 24000
            assert (a["charStartTimesMs"][-1] + a["charDurationsMs"][-1]) / 1000 == pytest.approx(n, abs=0.002)


def test_stream_input_schedule_mode_and_flush(client):
    url = f"/v1/text-to-speech/{V}/stream-input?output_format=pcm_16000"
    with client.websocket_connect(url) as ws:
        ws.send_text(json.dumps({"text": " ", "generation_config": {"chunk_length_schedule": [50]}}))
        ws.send_text(json.dumps({"text": "Short text ", "flush": True}))
        first = json.loads(ws.receive_text())  # flushed below the schedule: audio comes anyway
        assert first["audio"] and "Short" in "".join(first["alignment"]["chars"])
        ws.send_text(json.dumps({"text": ""}))
        msgs = _ws_collect(ws)
    assert msgs[-1]["isFinal"] is True


def test_stream_input_bad_voice_and_auth(client):
    import openvox.app as app_module

    with client.websocket_connect("/v1/text-to-speech/nope/stream-input") as ws:
        assert json.loads(ws.receive_text())["error"] == "voice_not_found"
    app_module.svc.keys = KeyStore({hash_key("sekrit"): ApiKey("t", 1)})
    try:
        url = f"/v1/text-to-speech/{V}/stream-input?output_format=pcm_24000"
        with client.websocket_connect(url) as ws:  # key in the first message (browsers)
            ws.send_text(json.dumps({"text": " ", "xi_api_key": "wrong"}))
            assert json.loads(ws.receive_text())["error"] == "invalid_api_key"
        with client.websocket_connect(url, headers={"xi-api-key": "sekrit"}) as ws:
            ws.send_text(json.dumps({"text": "Hello. "}))
            ws.send_text(json.dumps({"text": ""}))
            assert _ws_collect(ws)[-1]["isFinal"] is True
        assert client.get("/v1/voices").status_code == 401
        assert client.get("/v1/voices", headers={"xi-api-key": "sekrit"}).status_code == 200
    finally:
        app_module.svc.keys = KeyStore({})


# ---- WebSocket multi-stream-input (Pipecat's ElevenLabsTTSService) ----------------------------------
def test_multi_stream_like_pipecat(client):
    url = f"/v1/text-to-speech/{V}/multi-stream-input?model_id=eleven_flash_v2_5&output_format=pcm_24000&auto_mode=true"
    with client.websocket_connect(url, headers={"xi-api-key": "anything"}) as ws:
        ws.send_text(json.dumps({"text": ""}))  # context-less keep-alive: ignored
        ws.send_text(json.dumps({"text": " ", "context_id": "c1", "voice_settings": {"speed": 1.0}}))
        ws.send_text(json.dumps({"text": "Hello there. ", "context_id": "c1"}))
        ws.send_text(json.dumps({"text": "How can I help you today?", "context_id": "c1"}))
        ws.send_text(json.dumps({"context_id": "c1", "flush": True}))
        ws.send_text(json.dumps({"context_id": "c1", "close_context": True}))
        msgs = _ws_collect(ws)
        assert msgs[-1] == {"isFinal": True, "contextId": "c1"}
        assert all(m.get("contextId") == "c1" for m in msgs)
        assert " ".join(_chars(msgs).split()) == "Hello there. How can I help you today?"

        # barge-in: close c2 mid-way without a flush, start c3; c3 must finish
        ws.send_text(json.dumps({"text": " ", "context_id": "c2"}))
        ws.send_text(json.dumps({"text": "This is a long answer that will be cut off. And more", "context_id": "c2"}))
        ws.send_text(json.dumps({"context_id": "c2", "close_context": True}))
        ws.send_text(json.dumps({"text": " ", "context_id": "c3"}))
        ws.send_text(json.dumps({"text": "Sure.", "context_id": "c3"}))
        ws.send_text(json.dumps({"context_id": "c3", "flush": True}))
        ws.send_text(json.dumps({"context_id": "c3", "close_context": True}))
        finals, seen = set(), []
        while finals != {"c2", "c3"}:
            m = json.loads(ws.receive_text())
            seen.append(m)
            if m.get("isFinal"):
                finals.add(m["contextId"])
        c2 = _chars([m for m in seen if m.get("contextId") == "c2"])
        assert "And more" not in c2  # unflushed text of a closed context is dropped
        assert _chars([m for m in seen if m.get("contextId") == "c3"]).strip() == "Sure."
        ws.send_text(json.dumps({"close_socket": True}))


def test_multi_stream_context_limit(client):
    import openvox.app as app_module

    url = f"/v1/text-to-speech/{V}/multi-stream-input?output_format=pcm_24000"
    limit = app_module.settings.max_contexts_per_socket
    with client.websocket_connect(url) as ws:
        for i in range(limit + 1):
            ws.send_text(json.dumps({"text": " ", "context_id": f"c{i}"}))
        m = json.loads(ws.receive_text())
        assert m["error"] == "max_active_conversations" and m["contextId"] == f"c{limit}"


def test_multi_stream_reply_end_is_spoken_in_full_and_in_order(client):
    """Pipecat ends every reply with flush + close_context while audio is still being made, then may
    open the next context at once: the first reply must still be spoken in full, before isFinal."""
    url = f"/v1/text-to-speech/{V}/multi-stream-input?output_format=pcm_24000&auto_mode=true"
    one = "First reply, sentence one. Sentence two of the first reply. And a third one to finish."
    with client.websocket_connect(url) as ws:
        ws.send_text(json.dumps({"text": " ", "context_id": "a"}))
        ws.send_text(json.dumps({"text": one, "context_id": "a"}))
        ws.send_text(json.dumps({"context_id": "a", "flush": True}))
        ws.send_text(json.dumps({"context_id": "a", "close_context": True}))
        ws.send_text(json.dumps({"text": " ", "context_id": "b"}))
        ws.send_text(json.dumps({"text": "Second reply.", "context_id": "b"}))
        ws.send_text(json.dumps({"context_id": "b", "flush": True}))
        ws.send_text(json.dumps({"context_id": "b", "close_context": True}))
        ws.send_text(json.dumps({"context_id": "b", "close_context": True}))  # a late barge-in close: harmless
        seen, finals = [], set()
        while finals != {"a", "b"}:
            m = json.loads(ws.receive_text())
            seen.append(m)
            if m.get("isFinal"):
                finals.add(m["contextId"])
    assert " ".join(_chars([m for m in seen if m.get("contextId") == "a"]).split()) == one
    a_final = next(i for i, m in enumerate(seen) if m.get("isFinal") and m["contextId"] == "a")
    assert not any(m.get("audio") and m.get("contextId") == "a" for m in seen[a_final:])
