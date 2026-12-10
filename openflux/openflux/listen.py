"""/v2/listen: Flux-style turn-aware streaming over a WebSocket.

Client -> server: binary audio frames (encoding/sample_rate from the query string), and
JSON text frames {"type": "CloseStream" | "ForceEndTurn" | "Configure" | "KeepAlive"}.

Phase 6: API key check (openflux/auth.py) before the handshake is accepted, per-key stream
limits, an idle timeout (no audio or KeepAlive), drain on shutdown (openflux/serve.py), and one
summary log line per session.
Server -> client: Connected, then TurnInfo events; Error / Warning / Configure{Success,Failure}.

The TurnManager runs here on the event loop (cheap, pure Python); the Scheduler thread
does all model work and delivers one TickEvent per STT step, plus a TurnSignalEvent when
Smart Turn has judged a pause.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Optional

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ValidationError

from openflux.audio import AudioDecoder
from openflux.auth import ApiKey, presented_key
from openflux.gate import Gate
from openflux.logs import request_id_var
from openflux.protocol import (Configure, ConfigureFailure, ConfigureSuccess, Connected, Error, ListenParams,
                               TurnInfo, Warning, Word, merge_thresholds)
from openflux.scheduler import ClosedEvent, ErrorEvent, Scheduler, SchedulerFull, TickEvent, TurnSignalEvent
from openflux.session import Session
from openflux.stt.base import resolve_language
from openflux.turn import ConfidenceConfig, TickIn, TurnEventOut, TurnManager, TurnParams

log = logging.getLogger(__name__)


def tick_to_input(tick) -> TickIn:
    u = tick.stt
    return TickIn(start=u.start, end=u.end, pieces=list(u.pieces), eou=bool(u.eou),
                  vad_silence_s=float(tick.vad_silence_s), vad_speech_s=float(getattr(tick, "vad_speech_s", 0.0)),
                  final=bool(getattr(u, "final", False)))


def confidence_config(s, finalize: bool = False, punctuation: bool = False) -> ConfidenceConfig:
    return ConfidenceConfig(model_eou_confidence=s.model_eou_confidence, stop_s=s.turn_stop_ms / 1000,
                            turn_signals=bool(s.smart_turn), finalize=finalize,
                            fallback_s=s.turn_fallback_seconds, start_speech_s=s.turn_start_ms / 1000,
                            punctuation=punctuation)


def _languages(engine) -> tuple[list[str], Optional[str]]:
    """Languages a client may pick (multilingual STT models) and the default; ([], None) otherwise."""
    info = getattr(getattr(engine, "stt", None), "info", None)
    return list(getattr(info, "languages", None) or []), getattr(info, "default_language", None)


def _punctuates(engine) -> bool:
    info = getattr(getattr(engine, "stt", None), "info", None)
    return bool(getattr(info, "punctuation", False))


def _turn_params(p) -> TurnParams:
    return TurnParams(eot_threshold=p.eot_threshold, eager_eot_threshold=p.eager_eot_threshold,
                      eot_timeout_ms=p.eot_timeout_ms)


class _Closed(Exception):
    """We closed the connection ourselves (idle timeout, shutdown)."""


class ListenConnection:
    def __init__(self, ws: WebSocket, scheduler: Scheduler, engine, settings, gate: Optional[Gate] = None):
        self.ws = ws
        self.gate = gate or Gate()
        self.key: Optional[ApiKey] = None
        self.t_open = time.monotonic()
        self.audio_bytes = 0
        self.end_reason = "closed"
        self.scheduler = scheduler
        self.engine = engine
        self.settings = settings
        self.request_id = str(uuid.uuid4())
        self.seq = 0
        self.params: Optional[ListenParams] = None
        self.language: Optional[str] = None  # reported in TurnInfo (multilingual models)
        self.tm: Optional[TurnManager] = None
        self.session: Optional[Session] = None
        self.query: dict = {}
        self.recorded_events: Optional[list] = [] if settings.record_dir else None

    # ---- output --------------------------------------------------------------------------------
    async def send(self, msg: BaseModel) -> None:
        text = msg.model_dump_json(exclude_none=False)
        if self.recorded_events is not None:
            self.recorded_events.append(text)
        await self.ws.send_text(text)

    def _save_recording(self) -> None:
        """OPENFLUX_RECORD_DIR: <request_id>.wav (decoded 16 kHz audio) + .json (query + events)."""
        import os
        import wave

        import numpy as np

        if self.session is None or not self.session.recording:
            return
        d = self.settings.record_dir
        os.makedirs(d, exist_ok=True)
        base = os.path.join(d, f"{time.strftime('%Y%m%d-%H%M%S')}-{self.request_id[:8]}")
        pcm = np.concatenate(self.session.recording)
        with wave.open(base + ".wav", "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.scheduler.sample_rate)
            w.writeframes((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes())
        with open(base + ".json", "w", encoding="utf-8") as f:
            json.dump({"query": self.query, "events": [json.loads(e) for e in self.recorded_events]}, f, indent=1)
        log.info("recorded session %s -> %s.wav (%.1f s)", self.request_id, base, pcm.size / self.scheduler.sample_rate)

    def _ids(self) -> dict:
        ids = {"request_id": self.request_id, "sequence_id": self.seq}
        self.seq += 1
        return ids

    async def send_turn_events(self, events: list[TurnEventOut]) -> None:
        if self.tm is not None and self.tm.take_finalize_request() and self.session is not None:
            self.session.finalize(self.tm.finalize_until)
        for e in events:
            if e.event == "EndOfTurn" and self.session is not None:
                self.session.end_turn(e.audio_window_end)  # Smart Turn judges only the next turn's audio
            data = {k: v for k, v in vars(e).items() if k != "words"}
            if data["trigger"] is None:
                data.pop("trigger")
            words = [Word(**vars(w)) for w in e.words]
            await self.send(TurnInfo(**self._ids(), words=words, language=self.language, **data))

    async def error(self, code: str, description: str, ws_code: int = 1011) -> None:
        await self.send(Error(sequence_id=self._ids()["sequence_id"], code=code, description=description))
        await self.ws.close(ws_code)

    # ---- shutdown (Gate, on the event loop) -----------------------------------------------------
    async def notify_shutdown(self, grace_s: float) -> None:
        try:
            await self.send(Warning(**self._ids(), code="SERVER_SHUTTING_DOWN",
                                    description=f"the server is restarting; this session can continue for up "
                                                f"to {grace_s:.0f} s, then reconnect"))
        except Exception:  # noqa: BLE001 - client already gone
            pass

    async def close_for_shutdown(self) -> None:
        self.end_reason = "shutdown"
        try:
            await self.error("SHUTTING_DOWN", "the server is restarting; reconnect", 1012)
        except Exception:  # noqa: BLE001
            pass
        if self.session is not None:
            self.session.cancel()

    async def _authorize(self) -> bool:
        """Check the API key before the handshake; accept the WebSocket if allowed."""
        subprotocols = list(self.ws.scope.get("subprotocols") or [])
        key, subprotocol = presented_key(self.ws.headers, subprotocols)
        if subprotocol is None and subprotocols[:1] == ["token"]:
            subprotocol = "token"  # browsers require the server to pick one of the offered protocols
        if self.gate.keys.enabled:
            self.key = self.gate.keys.lookup(key)
            if self.key is None:
                log.warning("rejected /v2/listen: %s API key", "invalid" if key else "missing",
                            extra={"fields": {"client": _client(self.ws)}})
                await self.ws.close(code=1008)  # before accept: the client gets HTTP 403
                return False
        await self.ws.accept(subprotocol=subprotocol)
        return True

    # ---- connection ----------------------------------------------------------------------------
    async def run(self) -> None:
        request_id_var.set(self.request_id)  # every log line of this session carries it
        if not await self._authorize():
            return
        if self.gate.draining:
            return await self.error("SHUTTING_DOWN", "the server is restarting; try again shortly", 1013)
        if self.key is not None and not self.gate.keys.acquire(self.key):
            return await self.error("TOO_MANY_STREAMS", f"this API key is at its limit of "
                                                        f"{self.key.max_streams} concurrent streams", 1013)
        self.gate.connections.add(self)
        try:
            await self._run()
        finally:
            self.gate.connections.discard(self)
            if self.key is not None:
                self.gate.keys.release(self.key)
            self._log_summary()

    def _log_summary(self) -> None:
        p = self.params
        bps = (1 if p is not None and p.encoding.value == "mulaw" else 2) * (p.sample_rate if p is not None else 16000)
        log.info("session ended", extra={"fields": {
            "key": self.key.name if self.key else None, "reason": self.end_reason,
            "duration_s": round(time.monotonic() - self.t_open, 1), "audio_s": round(self.audio_bytes / bps, 1),
            "turns": self.tm.turn_index if self.tm is not None else 0}})

    async def _run(self) -> None:
        s = self.settings
        query = self.query = dict(self.ws.query_params)  # repeated keys (e.g. keyterm): last one wins; unsupported anyway
        try:
            self.params = ListenParams(**{"eot_threshold": s.default_eot_threshold,
                                          "eot_timeout_ms": s.default_eot_timeout_ms, **query})
        except ValidationError as e:
            msg = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
            return await self.error("BAD_REQUEST", msg, 1008)
        if self.scheduler is None:
            return await self.error("NOT_READY", "models are still loading", 1013)

        # Language (multilingual models): Flux's language_hint, one or more. One hint pins that
        # language; several mean "one of these", which the model can only do by detecting
        # automatically. Single-language models ignore hints (Warning below).
        hints = [h for h in self.ws.query_params.getlist("language_hint") if h.strip()]
        languages, default_lang = _languages(self.engine)
        language = None
        if languages:
            want = hints[0] if len(hints) == 1 else ("auto" if len(hints) > 1 and "auto" in languages else
                                                      (hints[0] if hints else None))
            try:
                language = resolve_language(want, languages, default_lang)
            except ValueError as e:
                return await self.error("BAD_REQUEST", f"language_hint: {e}", 1008)
            self.language = None if language == "auto" else language

        decoder = AudioDecoder(self.params.encoding.value, self.params.sample_rate, self.scheduler.sample_rate)
        try:
            self.session = Session(self.scheduler, decoder=decoder,
                                   language=language if languages and hints else None)
        except SchedulerFull as e:
            return await self.error("AT_CAPACITY", str(e), 1013)
        if s.record_dir:
            self.session.recording = []
        self.tm = TurnManager(_turn_params(self.params),
                              confidence_config(s, finalize=bool(getattr(self.engine, "can_finalize", False)),
                                                punctuation=_punctuates(self.engine)))
        await self.send(Connected(**self._ids()))
        for unsupported in ("keyterm", "language_hint", "redact", "numerals", "profanity_filter"):
            if unsupported == "language_hint" and (languages or not hints):
                continue
            if unsupported in query:
                await self.send(Warning(**self._ids(), code="UNSUPPORTED_PARAMETER",
                                        description=f"'{unsupported}' is not supported and was ignored"))

        pump = asyncio.create_task(self._pump())
        drain: Optional[asyncio.Task] = None
        try:
            await self._receive()
            # After CloseStream: the pump sends the remaining events and closes the socket. Keep
            # reading meanwhile, so a client that leaves early is noticed (and its unprocessed audio
            # dropped) and ping/pong keeps flowing while a backlog is finished.
            drain = asyncio.create_task(self._drain())
            await asyncio.wait({pump, drain}, return_when=asyncio.FIRST_COMPLETED)
            if not pump.done():
                drain.result()  # raises WebSocketDisconnect -> cancel below
            pump.result()
        except Exception as e:  # noqa: BLE001 - client gone (disconnect / failed send): free the stream
            if isinstance(e, WebSocketDisconnect):
                self.end_reason = "client_left" if self.end_reason == "closed" else self.end_reason
            elif not isinstance(e, _Closed):
                self.end_reason = f"error: {type(e).__name__}"
                log.info("listen ended: %s: %s", type(e).__name__, e)
            self.session.cancel()
            pump.cancel()
        finally:
            if drain is not None:
                drain.cancel()
            if s.record_dir:
                try:
                    self._save_recording()
                except Exception as e:  # noqa: BLE001 - debugging aid only
                    log.warning("could not save the recording: %s: %s", type(e).__name__, e)

    async def _drain(self) -> None:
        """Read and discard client frames after CloseStream until the client disconnects."""
        while True:
            msg = await self.ws.receive()
            if msg["type"] == "websocket.disconnect":
                raise WebSocketDisconnect()

    async def _receive(self) -> None:
        idle = self.settings.idle_timeout_seconds
        while True:
            try:
                msg = await asyncio.wait_for(self.ws.receive(), idle) if idle > 0 else await self.ws.receive()
            except asyncio.TimeoutError:
                self.end_reason = "idle_timeout"
                await self.error("IDLE_TIMEOUT", f"no audio or KeepAlive for {idle:.0f} s", 1011)
                raise _Closed() from None
            if msg["type"] == "websocket.disconnect":
                raise WebSocketDisconnect()
            if msg.get("bytes"):
                self.audio_bytes += len(msg["bytes"])
                self.session.send_audio(msg["bytes"])
                continue
            if not msg.get("text"):
                continue
            try:
                data = json.loads(msg["text"])
                kind = data.get("type")
            except (ValueError, AttributeError):
                data, kind = None, None
            if kind == "CloseStream":
                self.session.finish()
                return
            if kind == "KeepAlive":
                continue
            if kind == "ForceEndTurn":
                await self.send_turn_events(self.tm.force_end())
            elif kind == "Configure":
                await self._configure(data)
            else:
                await self.send(Warning(**self._ids(), code="UNKNOWN_MESSAGE",
                                        description=f"unsupported message type {kind!r}"))

    async def _configure(self, data: dict) -> None:
        try:
            cfg = Configure(**data)
            if cfg.thresholds is not None:
                self.params = ListenParams(**{**self.params.model_dump(),
                                              **merge_thresholds(self.params, cfg.thresholds).model_dump()})
                self.tm.configure(_turn_params(self.params))
        except (ValidationError, ValueError) as e:
            await self.send(ConfigureFailure(**self._ids(), code="INVALID_CONFIGURE", description=str(e)))
            return
        p = self.params
        await self.send(ConfigureSuccess(**self._ids(), thresholds={
            "eot_threshold": p.eot_threshold, "eager_eot_threshold": p.eager_eot_threshold,
            "eot_timeout_ms": p.eot_timeout_ms}))

    async def _pump(self) -> None:
        while True:
            ev = await self.session.next_event()
            if isinstance(ev, TickEvent):
                seen = getattr(ev.tick.stt, "language", None)
                if seen and seen != "auto":
                    self.language = seen
                await self.send_turn_events(self.tm.on_tick(tick_to_input(ev.tick)))
            elif isinstance(ev, TurnSignalEvent):
                sig = ev.signal
                await self.send_turn_events(self.tm.on_turn_signal(sig.p_complete, sig.pause_start, sig.audio_end))
            elif isinstance(ev, ErrorEvent):
                await self.send(Error(sequence_id=self._ids()["sequence_id"], code=ev.code,
                                      description=ev.description))
            elif isinstance(ev, ClosedEvent):
                await self.send_turn_events(self.tm.finish())
                await self.ws.close()
                return


def _client(ws: WebSocket) -> Optional[str]:
    c = ws.client
    return f"{c.host}:{c.port}" if c else None


async def handle_listen(ws: WebSocket, scheduler: Optional[Scheduler], engine, settings,
                        gate: Optional[Gate] = None) -> None:
    await ListenConnection(ws, scheduler, engine, settings, gate).run()
