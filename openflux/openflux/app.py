"""FastAPI entry point.

Phase 0: /health, /ready, background model loading.
Phase 2: one Scheduler thread owns the GPU; /debug/stream exposes raw per-step output.
Phase 3: /v2/listen (Flux-style turn events) replaces /debug/stream for clients.
Phase 5: any STT adapter (openflux.stt) + Silero VAD + Smart Turn.
Phase 6: API keys (openflux/auth.py), JSON logs, drain on shutdown (run it with openflux/serve.py).
"""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from typing import Optional

import os

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from openflux.auth import KeyStore, presented_key
from openflux.config import settings
from openflux.gate import Gate
from openflux.listen import handle_listen
from openflux.logs import setup_logging
from openflux.protocol import Error
from openflux.scheduler import ClosedEvent, ErrorEvent, Scheduler, SchedulerFull, TickEvent, TurnSignalEvent
from openflux.stt.base import pieces_text
from openflux.session import Session

setup_logging(settings.log_format, settings.log_level)
log = logging.getLogger("openflux")


class _State:
    engine = None  # openflux.engine.stream.Engine (or a test double)
    scheduler: Optional[Scheduler] = None
    load_error: Optional[str] = None
    device: Optional[str] = None  # GPU the STT model runs on (for /stats), if any
    gate: Gate = Gate()  # API keys, live sessions, draining (rebuilt from settings at startup)


state = _State()


# ---- hooks for openflux/serve.py (graceful shutdown) ----------------------------------------------
def begin_drain(grace_s: float) -> int:
    return state.gate.begin_drain(grace_s)


def live_sessions() -> int:
    return len(state.gate.connections)


def close_all_sessions() -> None:
    state.gate.close_all()


def _authorized(headers, subprotocols=()) -> bool:
    """For /stats and /debug/stream: same keys as /v2/listen (no limit counted)."""
    if not state.gate.keys.enabled:
        return True
    key, _ = presented_key(headers, list(subprotocols))
    return state.gate.keys.lookup(key) is not None


async def _load_models() -> None:
    try:
        from openflux.engine.build import build_engine  # lazy: the API runs without torch/NeMo

        engine = await asyncio.to_thread(build_engine, settings, None, min(settings.max_batch, settings.max_sessions))
        scheduler = Scheduler(engine, max_streams=settings.max_sessions,
                              max_backlog_seconds=settings.max_backlog_seconds, sample_rate=engine.sample_rate,
                              max_batch=settings.max_batch)
        scheduler.start()
        state.device = getattr(engine.stt, "device", None)
        state.engine, state.scheduler = engine, scheduler
        info = engine.stt.info
        log.info("Ready: %s via %s (%s, CUDA graphs %s, own end-of-utterance %s), Smart Turn %s; "
                 "up to %d streams, batches of up to %d", info.model, info.backend, settings.precision,
                 "on" if engine.cuda_graphs else "off", "yes" if info.has_eou else "no",
                 "on" if engine.smart_turn else "off", settings.max_sessions, settings.max_batch)
    except Exception as e:  # noqa: BLE001 - surface any load failure through /ready
        state.load_error = f"{type(e).__name__}: {e}"
        log.exception("Model loading failed")


@asynccontextmanager
async def lifespan(app: FastAPI):
    state.gate = Gate(KeyStore.from_settings(settings))
    log.info("API keys: %s", f"{len(state.gate.keys)} key(s)" if state.gate.keys.enabled else "off (no keys set)")
    # Load in the background so /health answers (and the container stays "alive") during the
    # multi-minute first download; /ready flips to 200 when done.
    task = asyncio.create_task(_load_models()) if settings.load_models else None
    yield
    if task and not task.done():
        task.cancel()
    if state.scheduler:
        state.scheduler.stop()


app = FastAPI(title="OpenFlux", version="0.0.1", lifespan=lifespan)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.get("/ready")
async def ready() -> JSONResponse:
    e, sch = state.engine, state.scheduler
    ok = sch is not None and not state.gate.draining
    body = {
        "ready": ok,
        "draining": state.gate.draining,
        "stt_backend": settings.stt_backend,
        "asr_model": settings.asr_model,
        "error": state.load_error,
        "auth": state.gate.keys.enabled,
    }
    if sch is not None:
        body["streams"] = _stream_stats(sch)
        if hasattr(e, "describe"):
            body["engine"] = e.describe()
    return JSONResponse(body, status_code=200 if ok else 503)


def _stream_stats(sch: Scheduler) -> dict:
    return {**sch.stats.snapshot(step_seconds=getattr(state.engine, "step_seconds", 0.16)),
            "max": sch.max_streams, "max_batch": sch.max_batch, "precision": settings.precision,
            "cuda_graphs": bool(getattr(state.engine, "cuda_graphs", False))}


def _gpu_stats() -> Optional[dict]:
    dev = state.device
    if state.engine is None or not str(dev or "").startswith("cuda"):
        return None
    import torch  # loaded with the models

    if not torch.cuda.is_available():
        return None
    free, total = torch.cuda.mem_get_info(dev)
    mb = lambda b: round(b / 2**20)  # noqa: E731
    return {"name": torch.cuda.get_device_name(dev), "used_mb": mb(total - free), "total_mb": mb(total),
            "allocated_mb": mb(torch.cuda.memory_allocated(dev)),
            "reserved_mb": mb(torch.cuda.memory_reserved(dev))}


@app.get("/stats")
async def stats(request: Request) -> JSONResponse:
    """Live load metrics for the demo page and bench/load_test.py (polled about once a second)."""
    if not _authorized(request.headers):
        return JSONResponse({"error": "UNAUTHORIZED"}, status_code=401)
    sch = state.scheduler
    if sch is None:
        return JSONResponse({"ready": False, "error": state.load_error}, status_code=503)
    st = getattr(state.engine, "smart_turn", None)
    return JSONResponse({"ready": True, "streams": _stream_stats(sch), "gpu": _gpu_stats(),
                         "smart_turn": st.stats() if st is not None and hasattr(st, "stats") else None})


# ---- /debug/stream (Phase 2; development only) ----------------------------------------------------
async def _reject(ws: WebSocket, code: str, description: str, ws_code: int) -> None:
    await ws.send_json(Error(code=code, description=description).model_dump())
    await ws.close(ws_code)


def _tick_json(tick) -> dict:
    u = tick.stt
    return {
        "type": "Tick",
        "start": round(u.start, 3),
        "end": round(u.end, 3),
        "pieces": [p.text for p in u.pieces],
        "text": pieces_text(u.pieces),
        "eou": bool(u.eou),
        "vad_silence": round(tick.vad_silence_s, 3),
    }


async def _pump(ws: WebSocket, session: Session) -> None:
    """Scheduler events -> client, until the stream is closed."""
    while True:
        ev = await session.next_event()
        if isinstance(ev, TickEvent):
            await ws.send_json(_tick_json(ev.tick))
        elif isinstance(ev, TurnSignalEvent):
            await ws.send_json({"type": "TurnSignal", "p_complete": round(ev.signal.p_complete, 3),
                                "pause_start": round(ev.signal.pause_start, 3)})
        elif isinstance(ev, ErrorEvent):
            await ws.send_json(Error(code=ev.code, description=ev.description).model_dump())
        elif isinstance(ev, ClosedEvent):
            await ws.close()
            return


@app.websocket("/debug/stream")
async def debug_stream(ws: WebSocket) -> None:
    """Raw engine output: one {"type":"Tick"} per STT step, and {"type":"TurnSignal"} when Smart Turn
    has judged a pause. Audio: linear16, 16 kHz, mono.
    Send {"type":"CloseStream"} to flush; the server closes the socket when done."""
    if not _authorized(ws.headers, ws.scope.get("subprotocols") or []):
        return await ws.close(code=1008)
    sp = ws.scope.get("subprotocols") or []
    await ws.accept(subprotocol="token" if sp[:1] == ["token"] else None)
    if not settings.debug_endpoints:
        return await _reject(ws, "NOT_ENABLED", "set OPENFLUX_DEBUG_ENDPOINTS=1", 1008)
    if state.scheduler is None:
        return await _reject(ws, "NOT_READY", "models are still loading", 1013)
    try:
        session = Session(state.scheduler)
    except SchedulerFull as e:
        return await _reject(ws, "AT_CAPACITY", str(e), 1013)

    pump = asyncio.create_task(_pump(ws, session))
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                raise WebSocketDisconnect()
            if msg.get("bytes"):
                session.send_audio(msg["bytes"])
            elif msg.get("text"):
                try:
                    kind = json.loads(msg["text"]).get("type")
                except (ValueError, AttributeError):
                    kind = None
                if kind == "CloseStream":
                    session.finish()
                    break
        await pump  # flush: remaining ticks, then the server closes the socket
    except Exception as e:  # noqa: BLE001 - client gone (disconnect / failed send): free the stream
        if not isinstance(e, WebSocketDisconnect):
            log.info("debug stream %d ended: %s: %s", session.id, type(e).__name__, e)
        session.cancel()
        pump.cancel()


# ---- /v2/listen (Phase 3): Flux-style turn events ----------------------------------------------------
@app.websocket("/v2/listen")
async def listen(ws: WebSocket) -> None:
    await handle_listen(ws, state.scheduler, state.engine, settings, state.gate)


# ---- browser demo at / ---------------------------------------------------------------------------------
_CLIENT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "client")

if os.path.isdir(_CLIENT_DIR):
    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(os.path.join(_CLIENT_DIR, "index.html"))

    app.mount("/client", StaticFiles(directory=_CLIENT_DIR), name="client")
