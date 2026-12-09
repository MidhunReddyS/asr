"""/v2/listen: Flux-style turn-aware streaming over a WebSocket.

Client -> server: binary audio frames (encoding/sample_rate from the query string), and
JSON text frames {"type": "CloseStream" | "ForceEndTurn" | "Configure"}.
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
from openflux.protocol import (Configure, ConfigureFailure, ConfigureSuccess, Connected, Error, ListenParams,
                               TurnInfo, Warning, Word, merge_thresholds)
from openflux.scheduler import ClosedEvent, ErrorEvent, Scheduler, SchedulerFull, TickEvent, TurnSignalEvent
from openflux.session import Session
from openflux.turn import ConfidenceConfig, TickIn, TurnEventOut, TurnManager, TurnParams

log = logging.getLogger(__name__)


def tick_to_input(tick) -> TickIn:
    u = tick.stt
    return TickIn(start=u.start, end=u.end, pieces=list(u.pieces), eou=bool(u.eou),
                  vad_silence_s=float(tick.vad_silence_s), final=bool(getattr(u, "final", False)))


def confidence_config(s, finalize: bool = False) -> ConfidenceConfig:
    return ConfidenceConfig(model_eou_confidence=s.model_eou_confidence, stop_s=s.turn_stop_ms / 1000,
                            turn_signals=bool(s.smart_turn), finalize=finalize,
                            fallback_s=s.turn_fallback_seconds)


def _turn_params(p) -> TurnParams:
    return TurnParams(eot_threshold=p.eot_threshold, eager_eot_threshold=p.eager_eot_threshold,
                      eot_timeout_ms=p.eot_timeout_ms)


class ListenConnection:
    def __init__(self, ws: WebSocket, scheduler: Scheduler, engine, settings):
        self.ws = ws
        self.scheduler = scheduler
        self.engine = engine
        self.settings = settings
        self.request_id = str(uuid.uuid4())
        self.seq = 0
        self.params: Optional[ListenParams] = None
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
            await self.send(TurnInfo(**self._ids(), words=words, **data))

    async def error(self, code: str, description: str, ws_code: int = 1011) -> None:
        await self.send(Error(sequence_id=self._ids()["sequence_id"], code=code, description=description))
        await self.ws.close(ws_code)

    # ---- connection ----------------------------------------------------------------------------
    async def run(self) -> None:
        await self.ws.accept()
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

        decoder = AudioDecoder(self.params.encoding.value, self.params.sample_rate, self.scheduler.sample_rate)
        try:
            self.session = Session(self.scheduler, decoder=decoder)
        except SchedulerFull as e:
            return await self.error("AT_CAPACITY", str(e), 1013)
        if s.record_dir:
            self.session.recording = []
        self.tm = TurnManager(_turn_params(self.params),
                              confidence_config(s, finalize=bool(getattr(self.engine, "can_finalize", False))))
        await self.send(Connected(**self._ids()))
        for unsupported in ("keyterm", "language_hint", "redact", "numerals", "profanity_filter"):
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
            if not isinstance(e, WebSocketDisconnect):
                log.info("listen %s ended: %s: %s", self.request_id, type(e).__name__, e)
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
        while True:
            msg = await self.ws.receive()
            if msg["type"] == "websocket.disconnect":
                raise WebSocketDisconnect()
            if msg.get("bytes"):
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


async def handle_listen(ws: WebSocket, scheduler: Optional[Scheduler], engine, settings) -> None:
    await ListenConnection(ws, scheduler, engine, settings).run()
