"""ElevenLabs-compatible WebSocket APIs.

  /v1/text-to-speech/{voice_id}/stream-input         one context per socket
  /v1/text-to-speech/{voice_id}/multi-stream-input   many contexts per socket (context_id), as Pipecat uses

Query: model_id (accepted, any), output_format (default OPENVOX_DEFAULT_OUTPUT_FORMAT), auto_mode,
inactivity_timeout (s, max 180), language_code, sync_alignment / enable_logging /
apply_text_normalization / enable_ssml_parsing (accepted, ignored).

Client -> server (JSON text messages):
  {"text": " ", "voice_settings": {...}, "generation_config": {"chunk_length_schedule": [...]},
   "xi_api_key": "..."}                     first message of a context (the key only if not in a header)
  {"text": "Hello ", "flush": false, "try_trigger_generation": false}
  {"flush": true}                           synthesize everything buffered now
  stream-input:  {"text": ""}               end of input: speak the rest, send isFinal, close
  multi:         {"text": "", "context_id": c}     keep-alive (no-op)
                 {"context_id": c, "close_context": true}   end that context, then isFinal. Right after a
                                            flush (end of a reply): everything is spoken. Otherwise (or a
                                            second close of the same context) it is a barge-in: unflushed
                                            text and sentences not yet started are dropped
                 {"close_socket": true}     stop everything and close

Server -> client:
  {"audio": "<base64>", "isFinal": null, "alignment": {...}, "normalizedAlignment": {...}[, "contextId": c]}
  {"isFinal": true[, "contextId": c]}
  {"error": "<code>", "message": "..."[, "contextId": c]}
Alignment: {"chars": [...], "charStartTimesMs": [...], "charDurationsMs": [...]}, relative to that message's audio.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
import uuid
from typing import Optional

from fastapi import WebSocket, WebSocketDisconnect

from openvox import align
from openvox.context import VoiceContext
from openvox.encode import FormatError, parse_format
from openvox.logs import request_id_var
from openvox.scheduler import SchedulerFull
from openvox.service import Service
from openvox.tts.base import VoiceSettings

log = logging.getLogger("openvox.ws")


def _qbool(v: Optional[str], default: bool = False) -> bool:
    return default if v is None else v.strip().lower() in ("1", "true", "yes")


class _Closing(Exception):
    def __init__(self, code: int = 1000):
        self.code = code


class StreamInput:
    def __init__(self, ws: WebSocket, svc: Service, voice_id: str, multi: bool):
        self.ws = ws
        self.svc = svc
        self.voice_id = voice_id
        self.multi = multi
        self.request_id = str(uuid.uuid4())
        self.contexts: dict[str, VoiceContext] = {}  # open (accepting text)
        self.closing: dict[VoiceContext, str] = {}  # input ended, still speaking -> its id
        self.pumps: dict[VoiceContext, asyncio.Task] = {}
        self.all_contexts: list[VoiceContext] = []  # for the usage line at the end
        self.send_lock = asyncio.Lock()
        self.key = None
        self.counted = False
        self.base_settings = VoiceSettings()
        self.audio_s = 0.0
        self.first_audio_ms: Optional[float] = None
        self.started = time.monotonic()
        self.end_reason = "client_closed"

    # ---- plumbing ---------------------------------------------------------------------------------
    async def send(self, obj: dict) -> None:
        async with self.send_lock:
            await self.ws.send_text(json.dumps(obj))

    async def error(self, code: str, message: str, ctx_id: Optional[str] = None, close: Optional[int] = None):
        msg = {"error": code, "message": message}
        if ctx_id is not None:
            msg["contextId"] = ctx_id
        try:
            await self.send(msg)
            if close:
                await self.ws.close(close)
        except Exception:  # noqa: BLE001 - client already gone
            pass
        if close:
            raise _Closing(close)

    async def close_for_shutdown(self) -> None:
        self.end_reason = "server_shutdown"
        try:
            await self.error("server_shutting_down", "the server is restarting; reconnect", close=1012)
        except _Closing:
            pass

    # ---- main -------------------------------------------------------------------------------------
    async def run(self) -> None:
        request_id_var.set(self.request_id)
        ws, svc, q = self.ws, self.svc, self.ws.query_params
        sp = ws.scope.get("subprotocols") or []
        await ws.accept(subprotocol="token" if sp[:1] == ["token"] else None)
        svc.sessions.add(self)
        try:
            await self._serve(q)
        except _Closing:
            pass
        except WebSocketDisconnect:
            pass
        except Exception as e:  # noqa: BLE001
            self.end_reason = f"error: {type(e).__name__}"
            log.exception("stream-input failed")
        finally:
            svc.sessions.discard(self)
            for t in self.pumps.values():
                t.cancel()
            for c in list(self.contexts.values()) + list(self.closing):
                c.close()
            if self.counted and self.key is not None:
                svc.keys.release(self.key)
            log.info("session ended", extra={"fields": {
                "endpoint": "multi-stream-input" if self.multi else "stream-input", "voice": self.voice_id,
                "key": getattr(self.key, "name", None), "reason": self.end_reason,
                "contexts": len(self.all_contexts), "chars": sum(c.chars for c in self.all_contexts),
                "audio_s": round(self.audio_s, 2), "first_audio_ms": self.first_audio_ms,
                "duration_s": round(time.monotonic() - self.started, 2)}})

    async def _serve(self, q) -> None:
        svc = self.svc
        if svc.draining:
            await self.error("server_shutting_down", "the server is restarting; try again", close=1013)
        if svc.scheduler is None:
            await self.error("not_ready", svc.load_error or "the model is still loading", close=1013)
        self.voice = svc.resolve_voice(self.voice_id)
        if self.voice is None:
            await self.error("voice_not_found", f"voice {self.voice_id!r} does not exist (GET /v1/voices)", close=1008)
        self.output_format = q.get("output_format") or svc.settings.default_output_format
        try:
            parse_format(self.output_format)
        except FormatError as e:
            await self.error("invalid_output_format", str(e), close=1008)
        self.auto_mode = _qbool(q.get("auto_mode"))
        self.language = svc.language_for(self.voice, q.get("language_code"))
        try:
            self.inactivity = min(180.0, max(1.0, float(q.get("inactivity_timeout") or
                                                        svc.settings.default_inactivity_timeout)))
        except ValueError:
            await self.error("invalid_request", "inactivity_timeout must be a number", close=1008)

        allowed, self.key = svc.lookup_key(self.ws.headers, self.ws.scope.get("subprotocols") or [])
        authed = allowed and (self.key is not None or not svc.keys.enabled)
        first = True
        while True:
            try:
                raw = await asyncio.wait_for(self.ws.receive_text(), timeout=self.inactivity)
            except asyncio.TimeoutError:
                self.end_reason = "inactivity_timeout"
                await self.error("input_timeout_exceeded",
                                 f"no message for {self.inactivity:.0f} s (inactivity_timeout); closing", close=1008)
            try:
                msg = json.loads(raw)
                if not isinstance(msg, dict):
                    raise ValueError
            except ValueError:
                await self.error("invalid_message", "messages must be JSON objects")
                continue
            if log.isEnabledFor(logging.DEBUG):
                log.debug("client: %s", {k: (v if k != "xi_api_key" else "***") for k, v in msg.items()})
            if first:
                first = False
                if not authed:
                    key = msg.get("xi_api_key") or str(msg.get("authorization") or "").replace("Bearer ", "").strip()
                    ok, self.key = svc.lookup_key(key=key or "")
                    if not ok:
                        self.end_reason = "unauthorized"
                        await self.error("invalid_api_key", "missing or invalid API key (xi-api-key)", close=1008)
                if self.key is not None:
                    if not svc.keys.acquire(self.key):
                        self.end_reason = "key_limit"
                        await self.error("too_many_concurrent_requests",
                                         f"key {self.key.name!r} is at its session limit", close=1013)
                    self.counted = True
            if self.multi:
                if await self._multi(msg):
                    return
            elif await self._single(msg):
                return

    # ---- contexts ---------------------------------------------------------------------------------
    def _open(self, ctx_id: str, msg: dict) -> Optional[VoiceContext]:
        vs = VoiceSettings.from_json(msg.get("voice_settings"), self.base_settings)
        if not self.multi:
            self.base_settings = vs
        sched = (msg.get("generation_config") or {}).get("chunk_length_schedule")
        ctx = VoiceContext(self.svc.scheduler, self.voice, vs, self.output_format, auto_mode=self.auto_mode,
                           schedule=sched if isinstance(sched, list) and sched else None, language=self.language)
        self.contexts[ctx_id] = ctx
        self.pumps[ctx] = asyncio.create_task(self._pump(ctx_id, ctx))
        self.all_contexts.append(ctx)
        return ctx

    async def _pump(self, ctx_id: str, ctx: VoiceContext) -> None:
        cid = {"contextId": ctx_id} if self.multi else {}
        try:
            while True:
                out = await ctx.next_output()
                if out.error:
                    await self.send({"error": "synthesis_failed", "message": out.error, **cid})
                    continue
                if out.audio or out.alignment:
                    a = align.to_ws(out.alignment) if out.alignment else None
                    if out.seconds and self.first_audio_ms is None:
                        self.first_audio_ms = round((time.monotonic() - self.started) * 1000)
                    self.audio_s += out.seconds
                    await self.send({"audio": base64.b64encode(out.audio).decode("ascii"), "isFinal": None,
                                     "normalizedAlignment": a, "alignment": a, **cid})
                if out.final:
                    if not ctx.closed:
                        log.debug("isFinal %s", ctx_id)
                        await self.send({"isFinal": True, **cid})
                    break
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - socket gone: the reader notices and cleans up
            pass
        finally:
            ctx.close()
            self.closing.pop(ctx, None)
            self.pumps.pop(ctx, None)
            if self.contexts.get(ctx_id) is ctx:
                del self.contexts[ctx_id]

    def _new_context(self, ctx_id: str, msg: dict) -> Optional[VoiceContext]:
        try:
            return self._open(ctx_id, msg)
        except SchedulerFull as e:
            asyncio.ensure_future(self.error("server_at_capacity", str(e), ctx_id if self.multi else None))
        return None

    @staticmethod
    def _text(msg: dict) -> Optional[str]:
        t = msg.get("text")
        return t if isinstance(t, str) else None

    async def _single(self, msg: dict) -> bool:
        ctx = self.contexts.get("_")
        text = self._text(msg)
        if ctx is None:
            ctx = self._new_context("_", msg)
            if ctx is None:
                raise _Closing(1013)
        if text == "":  # end of input
            ctx.end_input()
            self.closing[ctx] = "_"
            del self.contexts["_"]
            task = self.pumps.get(ctx)
            if task is not None:
                await task
            self.end_reason = "completed"
            await self.ws.close(1000)
            return True
        if text:
            ctx.add_text(text, flush=bool(msg.get("flush")), try_trigger=bool(msg.get("try_trigger_generation")))
        elif msg.get("flush"):
            ctx.flush()
        return False

    async def _multi(self, msg: dict) -> bool:
        if msg.get("close_socket"):
            self.end_reason = "close_socket"
            await self.ws.close(1000)
            return True
        ctx_id = str(msg.get("context_id") or msg.get("contextId") or "default")
        text = self._text(msg)
        if msg.get("close_context"):
            ctx = self.contexts.pop(ctx_id, None)
            if ctx is not None:
                self.closing[ctx] = ctx_id
                if ctx.last_was_flush:  # end of a reply (Pipecat: flush, then close_context): speak it all
                    ctx.end_input()
                else:  # closed mid-reply: a barge-in. Stop making audio nobody will play.
                    ctx.interrupt()
            else:  # closing a context that is already closed: also a barge-in (Pipecat interrupts every context)
                for c, cid in self.closing.items():
                    if cid == ctx_id:
                        c.interrupt()
            return False
        ctx = self.contexts.get(ctx_id)
        if ctx is None:
            if not text and "voice_settings" not in msg:
                return False  # keep-alive (or flush) for a context that doesn't exist (yet)
            if len(self.contexts) >= self.svc.settings.max_contexts_per_socket:
                await self.error("max_active_conversations",
                                 f"at most {self.svc.settings.max_contexts_per_socket} open contexts per socket; "
                                 "close_context the ones you are done with", ctx_id)
                return False
            ctx = self._new_context(ctx_id, msg)
            if ctx is None:
                return False
        if text:
            ctx.add_text(text, flush=bool(msg.get("flush")), try_trigger=bool(msg.get("try_trigger_generation")))
        elif msg.get("flush"):
            ctx.flush()
        if text or msg.get("flush"):
            ctx.last_was_flush = bool(msg.get("flush"))
        return False


async def handle_stream_input(ws: WebSocket, svc: Service, voice_id: str, multi: bool) -> None:
    await StreamInput(ws, svc, voice_id, multi).run()
