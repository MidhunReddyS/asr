"""Service settings, read once from environment variables (OPENVOX_*)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.getenv(f"OPENVOX_{name}", default)


def _flag(name: str, default: str) -> bool:
    return _env(name, default).strip().lower() not in ("0", "false", "no", "off", "")


def _pairs(raw: str) -> dict[str, str]:
    """'a=b, c=d' -> {'a': 'b', 'c': 'd'}"""
    out = {}
    for part in raw.split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            if k.strip() and v.strip():
                out[k.strip()] = v.strip()
    return out


@dataclass(frozen=True)
class Settings:
    # ---- TTS adapter (openvox/tts/__init__.py BACKENDS) and its model ----
    tts_backend: str = field(default_factory=lambda: _env("TTS_BACKEND", "kokoro"))
    kokoro_model: str = field(default_factory=lambda: _env("KOKORO_MODEL", "/models/kokoro/kokoro-v1.0.onnx"))
    kokoro_voices: str = field(default_factory=lambda: _env("KOKORO_VOICES", "/models/kokoro/voices-v1.0.bin"))
    device: str = field(default_factory=lambda: _env("DEVICE", "cuda"))
    # ONNX Runtime threads per inference (0 = its default: all cores).
    onnx_threads: int = field(default_factory=lambda: int(_env("ONNX_THREADS", "0")))
    # Fetch missing model files on start (into the models volume).
    download_models: bool = field(default_factory=lambda: _flag("DOWNLOAD_MODELS", "1"))
    # tone backend (tests / load tests): compute seconds per audio second to pretend.
    tone_rtf: float = field(default_factory=lambda: float(_env("TONE_RTF", "0")))
    # Set to 0 to start the API without a model (unit tests).
    load_models: bool = field(default_factory=lambda: _flag("LOAD_MODELS", "1"))

    # ---- Scheduling / capacity ----
    # Worker threads running the model. GPU: 1-2 (more overlap CPU G2P with GPU work). CPU: 1, and let
    # ONNX Runtime use the cores.
    workers: int = field(default_factory=lambda: int(_env("WORKERS", "1")))
    # Voice contexts open at once, server-wide (an HTTP request or a socket context is one).
    max_streams: int = field(default_factory=lambda: int(_env("MAX_STREAMS", "64")))
    max_contexts_per_socket: int = field(default_factory=lambda: int(_env("MAX_CONTEXTS_PER_SOCKET", "10")))
    max_text_chars: int = field(default_factory=lambda: int(_env("MAX_TEXT_CHARS", "10000")))

    # ---- Voices ----
    default_voice: str = field(default_factory=lambda: _env("DEFAULT_VOICE", "af_heart"))
    # Map other voice ids (e.g. the ElevenLabs ids already in your config) to ours:
    #   OPENVOX_VOICE_ALIASES=21m00Tcm4TlvDq8ikWAM=af_heart,pNInz6obpgDQGcFmaJgB=am_adam
    voice_aliases: dict = field(default_factory=lambda: _pairs(_env("VOICE_ALIASES", "")))
    # Use this voice for unknown voice ids instead of answering "voice_not_found". Empty = strict.
    fallback_voice: str = field(default_factory=lambda: _env("FALLBACK_VOICE", ""))
    default_output_format: str = field(default_factory=lambda: _env("DEFAULT_OUTPUT_FORMAT", "mp3_44100_128"))

    # ---- Access and operations ----
    api_keys: frozenset = field(
        default_factory=lambda: frozenset(k.strip() for k in _env("API_KEYS", "").split(",") if k.strip()))
    api_keys_file: str = field(default_factory=lambda: _env("API_KEYS_FILE", ""))
    key_max_streams: int = field(default_factory=lambda: int(_env("KEY_MAX_STREAMS", "0")))
    host: str = field(default_factory=lambda: _env("HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(_env("PORT", "8001")))
    log_format: str = field(default_factory=lambda: _env("LOG_FORMAT", "json"))
    log_level: str = field(default_factory=lambda: _env("LOG_LEVEL", "INFO"))
    access_log: bool = field(default_factory=lambda: _flag("ACCESS_LOG", "0"))
    shutdown_grace_seconds: float = field(default_factory=lambda: float(_env("SHUTDOWN_GRACE_SECONDS", "30")))
    # Socket closed after this long without a client message (ElevenLabs: inactivity_timeout, 20 s, max 180).
    default_inactivity_timeout: float = field(default_factory=lambda: float(_env("INACTIVITY_TIMEOUT_SECONDS", "20")))
    ws_ping_interval_s: float = field(default_factory=lambda: float(_env("WS_PING_INTERVAL_SECONDS", "20")))
    ws_max_message_bytes: int = field(default_factory=lambda: int(_env("WS_MAX_MESSAGE_BYTES", str(1 << 20))))

    @property
    def auth_enabled(self) -> bool:
        return bool(self.api_keys or self.api_keys_file)


settings = Settings()
