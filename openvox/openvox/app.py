"""FastAPI entry point: ElevenLabs-compatible text-to-speech on open models.

HTTP (body: {"text", "model_id", "voice_settings", "language_code", ...}; query: output_format):
  POST /v1/text-to-speech/{voice_id}                         whole file
  POST /v1/text-to-speech/{voice_id}/stream                  audio bytes as they are made
  POST /v1/text-to-speech/{voice_id}/with-timestamps         {"audio_base64", "alignment", "normalized_alignment"}
  POST /v1/text-to-speech/{voice_id}/stream/with-timestamps  the same, one JSON object per line, as made
WebSocket (openvox/ws.py):
  /v1/text-to-speech/{voice_id}/stream-input, /v1/text-to-speech/{voice_id}/multi-stream-input
Discovery: GET /v1/voices, /v1/voices/{voice_id}, /v1/models.
Operations: /health, /ready (503 until the model is loaded), /stats, browser demo at /.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Optional

from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict

from openvox import align
from openvox.auth import KeyStore
from openvox.config import settings
from openvox.context import VoiceContext
from openvox.encode import FormatError, parse_format
from openvox.logs import request_id_var, setup_logging
from openvox.scheduler import Scheduler, SchedulerFull
from openvox.service import Service
from openvox.tts.base import Voice, VoiceSettings
from openvox.ws import handle_stream_input

setup_logging(settings.log_format, settings.log_level)
log = logging.getLogger("openvox")

svc = Service(settings)


# ---- hooks for openvox/serve.py (graceful shutdown) ---------------------------------------------------
def begin_drain(grace_s: float) -> int:
    return svc.begin_drain()


def live_sessions() -> int:
    return len(svc.sessions)


def close_all_sessions() -> None:
    svc.close_all()


def _load(s) -> tuple:
    from openvox.tts import load_tts  # lazy: an adapter's heavy imports only when it is chosen

    t0 = time.monotonic()
    tts = load_tts(s)
    tts.warm_up()
    return tts, time.monotonic() - t0


async def load_models(s=settings) -> None:
    try:
        tts, secs = await asyncio.to_thread(_load, s)
        sch = Scheduler(tts, workers=s.workers, max_streams=s.max_streams)
        sch.start()
        svc.attach(tts, sch)
        log.info("Ready: %s via %s (%s, %d voices, alignment %s) in %.1f s; %d worker(s), up to %d streams",
                 tts.info.model, tts.info.backend, tts.info.details.get("device", "-"), len(svc.voices),
                 tts.info.alignment, secs, s.workers, s.max_streams)
    except Exception as e:  # noqa: BLE001 - surface any load failure through /ready
        svc.load_error = f"{type(e).__name__}: {e}"
        log.exception("Model loading failed")


@asynccontextmanager
async def lifespan(app: FastAPI):
    svc.keys = KeyStore.from_settings(settings)
    log.info("API keys: %s", f"{len(svc.keys)} key(s)" if svc.keys.enabled else "off (no keys set)")
    task = asyncio.create_task(load_models()) if settings.load_models else None
    yield
    if task and not task.done():
        task.cancel()
    if svc.scheduler:
        svc.scheduler.stop()


app = FastAPI(title="OpenVox", version="0.1.0", lifespan=lifespan)


def _err(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"detail": {"status": code, "message": message}}, status_code=status)


# ---- operations -------------------------------------------------------------------------------------
@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.get("/ready")
async def ready() -> JSONResponse:
    body: dict[str, Any] = {"ready": svc.ready, "draining": svc.draining, "tts_backend": settings.tts_backend,
                            "error": svc.load_error, "auth": svc.keys.enabled}
    if svc.tts is not None:
        body["tts"] = svc.tts.describe()
        body["voices"] = len(svc.voices)
    return JSONResponse(body, status_code=200 if svc.ready else 503)


@app.get("/stats")
async def stats(request: Request) -> JSONResponse:
    ok, _ = svc.lookup_key(request.headers)
    if not ok:
        return _err(401, "invalid_api_key", "missing or invalid API key")
    sch = svc.scheduler
    if sch is None:
        return JSONResponse({"ready": False, "error": svc.load_error}, status_code=503)
    return JSONResponse({"ready": True, "sessions": len(svc.sessions), **sch.counts(),
                         **sch.stats.snapshot(sch.n_workers), "sample_rate": sch.sample_rate,
                         "model": svc.tts.info.model})


# ---- discovery --------------------------------------------------------------------------------------
def _voice_json(v: Voice) -> dict:
    return {"voice_id": v.voice_id, "name": v.name, "category": "premade", "description": v.description or None,
            "labels": {"accent": v.accent, "gender": v.gender, "language": v.language},
            "preview_url": None, "fine_tuning": {"language": v.language.split("-")[0]},
            "verified_languages": [{"language": v.language.split("-")[0], "locale": v.language}]}


@app.get("/v1/voices")
async def voices(request: Request) -> JSONResponse:
    ok, _ = svc.lookup_key(request.headers)
    if not ok:
        return _err(401, "invalid_api_key", "missing or invalid API key")
    return JSONResponse({"voices": [_voice_json(v) for v in svc.voices.values()]})


@app.get("/v1/voices/{voice_id}")
async def voice(voice_id: str, request: Request) -> JSONResponse:
    ok, _ = svc.lookup_key(request.headers)
    if not ok:
        return _err(401, "invalid_api_key", "missing or invalid API key")
    v = svc.resolve_voice(voice_id)
    if v is None:
        return _err(404, "voice_not_found", f"voice {voice_id!r} does not exist")
    return JSONResponse(_voice_json(v))


@app.get("/v1/models")
async def models(request: Request) -> JSONResponse:
    ok, _ = svc.lookup_key(request.headers)
    if not ok:
        return _err(401, "invalid_api_key", "missing or invalid API key")
    if svc.tts is None:
        return JSONResponse([])
    i = svc.tts.info
    return JSONResponse([{"model_id": i.model, "name": f"{i.model} ({i.backend})", "can_do_text_to_speech": True,
                          "can_do_voice_conversion": False, "can_use_style": False, "can_use_speaker_boost": False,
                          "serves_pro_voices": False, "token_cost_factor": 1.0,
                          "description": f"Open model via OpenVox; any model_id is accepted and served by {i.model}",
                          "languages": [{"language_id": lang, "name": lang} for lang in i.languages],
                          "max_characters_request_free_user": settings.max_text_chars,
                          "max_characters_request_subscribed_user": settings.max_text_chars}])


# ---- HTTP text-to-speech -----------------------------------------------------------------------------
class TTSBody(BaseModel):
    model_config = ConfigDict(extra="allow")
    text: str
    model_id: Optional[str] = None
    voice_settings: Optional[dict] = None
    language_code: Optional[str] = None
    seed: Optional[int] = None


class _HttpSession:
    """An HTTP synthesis in progress: counted against the key, closed on shutdown or disconnect."""

    def __init__(self, ctx: VoiceContext, key):
        self.ctx, self.key = ctx, key

    async def close_for_shutdown(self) -> None:
        self.ctx.close()

    def release(self) -> None:
        self.ctx.close()
        svc.sessions.discard(self)
        if self.key is not None:
            svc.keys.release(self.key)


def _start(voice_id: str, body: TTSBody, request: Request) -> _HttpSession | JSONResponse:
    ok, key = svc.lookup_key(request.headers)
    if not ok:
        return _err(401, "invalid_api_key", "missing or invalid API key (xi-api-key header)")
    if svc.draining:
        return _err(503, "server_shutting_down", "the server is restarting; try again")
    if svc.scheduler is None:
        return _err(503, "not_ready", svc.load_error or "the model is still loading")
    v = svc.resolve_voice(voice_id)
    if v is None:
        return _err(404, "voice_not_found", f"voice {voice_id!r} does not exist (GET /v1/voices)")
    if not body.text.strip():
        return _err(400, "invalid_text", "text is empty")
    if len(body.text) > settings.max_text_chars:
        return _err(400, "text_too_long", f"at most {settings.max_text_chars} characters per request")
    fmt = request.query_params.get("output_format") or settings.default_output_format
    try:
        parse_format(fmt)
    except FormatError as e:
        return _err(400, "invalid_output_format", str(e))
    if key is not None and not svc.keys.acquire(key):
        return _err(429, "too_many_concurrent_requests", f"key {key.name!r} is at its session limit")
    try:
        ctx = VoiceContext(svc.scheduler, v, VoiceSettings.from_json(body.voice_settings), fmt, auto_mode=True,
                           language=svc.language_for(v, body.language_code))
    except SchedulerFull as e:
        if key is not None:
            svc.keys.release(key)
        return _err(429, "server_at_capacity", str(e))
    ctx.add_text(body.text)
    ctx.end_input()
    sess = _HttpSession(ctx, key)
    svc.sessions.add(sess)
    return sess


async def _outputs(sess: _HttpSession) -> AsyncIterator:
    t0 = time.monotonic()
    try:
        while True:
            out = await sess.ctx.next_output()
            if out.error:
                raise RuntimeError(out.error)
            yield out
            if out.final:
                break
    finally:
        sess.release()
        log.info("http tts", extra={"fields": {"chars": sess.ctx.chars, "audio_s": round(sess.ctx.audio_seconds, 2),
                                               "first_audio_ms": round((sess.ctx.first_audio_s or 0) * 1000),
                                               "duration_s": round(time.monotonic() - t0, 2)}})


def _headers(sess: _HttpSession, rid: str) -> dict:
    return {"request-id": rid, "x-character-count": str(len(sess.ctx.buffer.buf) + sess.ctx.chars)}


@app.post("/v1/text-to-speech/{voice_id}")
async def tts_convert(voice_id: str, body: TTSBody, request: Request) -> Response:
    sess = _start(voice_id, body, request)
    if isinstance(sess, JSONResponse):
        return sess
    rid = str(uuid.uuid4())
    request_id_var.set(rid)
    audio = bytearray()
    try:
        async for out in _outputs(sess):
            audio += out.audio
    except RuntimeError as e:
        return _err(500, "synthesis_failed", str(e))
    return Response(bytes(audio), media_type=sess.ctx.encoder.content_type, headers=_headers(sess, rid))


@app.post("/v1/text-to-speech/{voice_id}/stream")
async def tts_stream(voice_id: str, body: TTSBody, request: Request) -> Response:
    sess = _start(voice_id, body, request)
    if isinstance(sess, JSONResponse):
        return sess
    rid = str(uuid.uuid4())

    async def gen():
        request_id_var.set(rid)
        async for out in _outputs(sess):
            if out.audio:
                yield out.audio

    return StreamingResponse(gen(), media_type=sess.ctx.encoder.content_type, headers=_headers(sess, rid))


@app.post("/v1/text-to-speech/{voice_id}/with-timestamps")
async def tts_with_timestamps(voice_id: str, body: TTSBody, request: Request) -> Response:
    sess = _start(voice_id, body, request)
    if isinstance(sess, JSONResponse):
        return sess
    rid = str(uuid.uuid4())
    request_id_var.set(rid)
    audio, parts, t = bytearray(), [], 0.0
    try:
        async for out in _outputs(sess):
            audio += out.audio
            if out.alignment:
                parts.append((out.alignment, t))
            t += out.seconds
    except RuntimeError as e:
        return _err(500, "synthesis_failed", str(e))
    a = align.to_http(align.concat(parts))
    return JSONResponse({"audio_base64": base64.b64encode(bytes(audio)).decode("ascii"), "alignment": a,
                         "normalized_alignment": a}, headers=_headers(sess, rid))


@app.post("/v1/text-to-speech/{voice_id}/stream/with-timestamps")
async def tts_stream_with_timestamps(voice_id: str, body: TTSBody, request: Request) -> Response:
    sess = _start(voice_id, body, request)
    if isinstance(sess, JSONResponse):
        return sess
    rid = str(uuid.uuid4())

    async def gen():
        request_id_var.set(rid)
        t = 0.0
        async for out in _outputs(sess):
            if not out.audio and not out.alignment:
                continue
            a = align.to_http(out.alignment, t) if out.alignment else None
            t += out.seconds
            yield json.dumps({"audio_base64": base64.b64encode(out.audio).decode("ascii"), "alignment": a,
                              "normalized_alignment": a}) + "\n"

    return StreamingResponse(gen(), media_type="application/x-ndjson", headers=_headers(sess, rid))


# ---- WebSockets ---------------------------------------------------------------------------------------
@app.websocket("/v1/text-to-speech/{voice_id}/stream-input")
async def stream_input(ws: WebSocket, voice_id: str) -> None:
    await handle_stream_input(ws, svc, voice_id, multi=False)


@app.websocket("/v1/text-to-speech/{voice_id}/multi-stream-input")
async def multi_stream_input(ws: WebSocket, voice_id: str) -> None:
    await handle_stream_input(ws, svc, voice_id, multi=True)


# ---- browser demo at / ---------------------------------------------------------------------------------
_CLIENT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "client")

if os.path.isdir(_CLIENT_DIR):
    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(os.path.join(_CLIENT_DIR, "index.html"))

    app.mount("/client", StaticFiles(directory=_CLIENT_DIR), name="client")
