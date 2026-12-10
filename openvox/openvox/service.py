"""Process-wide state: the loaded adapter, the scheduler, voices, API keys and live sessions."""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

from openvox.auth import ApiKey, KeyStore, presented_key
from openvox.scheduler import Scheduler
from openvox.tts.base import StreamingTTS, Voice

log = logging.getLogger(__name__)


class Service:
    def __init__(self, settings, keys: Optional[KeyStore] = None):
        self.settings = settings
        self.keys = keys or KeyStore({})
        self.tts: Optional[StreamingTTS] = None
        self.scheduler: Optional[Scheduler] = None
        self.load_error: Optional[str] = None
        self.voices: dict[str, Voice] = {}
        self.draining = False
        self.sessions: set = set()  # live sockets / HTTP streams: objects with async close_for_shutdown()

    # ---- model -----------------------------------------------------------------------------------
    def attach(self, tts: StreamingTTS, scheduler: Scheduler) -> None:
        self.tts = tts
        self.voices = {v.voice_id: v for v in tts.voices()}
        self.scheduler = scheduler

    @property
    def ready(self) -> bool:
        return self.scheduler is not None and not self.draining

    def resolve_voice(self, voice_id: str) -> Optional[Voice]:
        vid = self.settings.voice_aliases.get(voice_id, voice_id)
        v = self.voices.get(vid)
        if v is None and self.settings.fallback_voice:
            v = self.voices.get(self.settings.fallback_voice)
        return v

    def language_for(self, voice: Voice, code: Optional[str]) -> Optional[str]:
        """ElevenLabs language_code ('es', 'en', 'pt') -> an adapter language, or None for the voice's own."""
        if not code or self.tts is None:
            return None
        code = code.lower().replace("_", "-")
        if voice.language == code or voice.language.startswith(code + "-"):
            return None
        langs = self.tts.info.languages
        for lang in langs:
            if lang == code or lang.startswith(code + "-") or code.startswith(lang + "-"):
                return lang
        return None  # unknown: speak in the voice's language rather than fail

    # ---- access ----------------------------------------------------------------------------------
    def lookup_key(self, headers=None, subprotocols=(), key: Optional[str] = None) -> tuple[bool, Optional[ApiKey]]:
        """(allowed, key). With no keys configured everything is allowed (key None)."""
        if not self.keys.enabled:
            return True, None
        if key is None and headers is not None:
            key, _ = presented_key(headers, list(subprotocols))
        k = self.keys.lookup(key)
        return k is not None, k

    # ---- shutdown (openvox/serve.py) --------------------------------------------------------------
    def begin_drain(self) -> int:
        self.draining = True
        return len(self.sessions)

    def close_all(self) -> None:
        for s in list(self.sessions):
            asyncio.ensure_future(s.close_for_shutdown())
