"""/v2/listen: Flux-style turn-aware streaming over a WebSocket.

Client -> server: binary audio frames (encoding/sample_rate from the query string), and
JSON text frames {"type": "CloseStream" | "ForceEndTurn" | "Configure"}.
Server -> client: Connected, then TurnInfo events; Error / Warning / Configure{Success,Failure}.

The TurnManager runs here on the event loop (cheap, pure Python); the Scheduler thread
does all model work and delivers one TickEvent per 160 ms step.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Optional

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ValidationError

from openflux.audio import AudioDecoder
from openflux.protocol import (Configure, ConfigureFailure, ConfigureSuccess, Connected, Error, ListenParams,
                               TurnInfo, Warning, Word, merge_thresholds)
from openflux.scheduler import ClosedEvent, ErrorEvent, Scheduler, SchedulerFull, TickEvent
from openflux.session import Session
from openflux.turn import ConfidenceConfig, TickIn, TurnEventOut, TurnManager, TurnParams

log = logging.getLogger(__name__)


def tick_to_input(tick, frame_seconds: float) -> TickIn:
    a = tick.asr
    return TickIn(
        start=a.frame_start * frame_seconds,
        end=(a.frame_start + a.n_frames) * frame_seconds,
        tokens=list(a.tokens),
        token_probs=list(a.token_probs),
        token_times=[f * frame_seconds for f in a.token_frames],
        eou=bool(tick.eou_emitted or tick.eob_emitted),
    )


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

    # ---- output --------------------------------------------------------------------------------
    async def send(self, msg: BaseModel) -> None:
        await self.ws.send_text(msg.model_dump_json(exclude_none=False))

    def _ids(self) -> dict:
        ids = {"request_id": self.request_id, "sequence_id": self.seq}
        self.seq += 1
        return ids

    async def send_turn_events(self, events: list[TurnEventOut]) -> None:
        for e in events:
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
        query = dict(self.ws.query_params)  # repeated keys (e.g. keyterm): last one wins; unsupported anyway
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
        self.tm = TurnManager(self.engine, _turn_params(self.params),
                              ConfidenceConfig(eou_confidence=s.eou_confidence, eou_ramp_s=s.eou_ramp_seconds))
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
        fs = self.engine.frame_seconds
        while True:
            ev = await self.session.next_event()
            if isinstance(ev, TickEvent):
                await self.send_turn_events(self.tm.on_tick(tick_to_input(ev.tick, fs)))
            elif isinstance(ev, ErrorEvent):
                await self.send(Error(sequence_id=self._ids()["sequence_id"], code=ev.code,
                                      description=ev.description))
            elif isinstance(ev, ClosedEvent):
                await self.send_turn_events(self.tm.finish())
                await self.ws.close()
                return


async def handle_listen(ws: WebSocket, scheduler: Optional[Scheduler], engine, settings) -> None:
    await ListenConnection(ws, scheduler, engine, settings).run()
