"""Service settings, read once from environment variables (OPENFLUX_*)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.getenv(f"OPENFLUX_{name}", default)


@dataclass(frozen=True)
class Settings:
    asr_model: str = field(default_factory=lambda: _env("ASR_MODEL", "nvidia/nemotron-speech-streaming-en-0.6b"))
    eou_model: str = field(default_factory=lambda: _env("EOU_MODEL", "nvidia/parakeet_realtime_eou_120m-v1"))
    # Nemotron lookahead [left, right] in 80 ms frames; right in {0,1,6,13} -> 80/160/560/1120 ms chunks.
    asr_att_context: tuple[int, int] = field(
        default_factory=lambda: tuple(int(x) for x in _env("ASR_ATT_CONTEXT", "70,1").split(","))  # type: ignore[misc]
    )
    device: str = field(default_factory=lambda: _env("DEVICE", "cuda"))
    # Set to 0 to start the API without models (unit tests, protocol work on a laptop).
    load_models: bool = field(default_factory=lambda: _env("LOAD_MODELS", "1") not in ("0", "false", "no"))

    # Audio the engine runs on internally. Client audio is converted to this.
    model_sample_rate: int = 16000
    chunk_ms: int = field(default_factory=lambda: int(_env("CHUNK_MS", "80")))

    max_sessions: int = field(default_factory=lambda: int(_env("MAX_SESSIONS", "32")))
    api_keys: frozenset[str] = field(
        default_factory=lambda: frozenset(k.strip() for k in _env("API_KEYS", "").split(",") if k.strip())
    )

    # Defaults for per-connection turn parameters (clients can override via query string).
    default_eot_threshold: float = field(default_factory=lambda: float(_env("DEFAULT_EOT_THRESHOLD", "0.7")))
    default_eot_timeout_ms: int = field(default_factory=lambda: int(_env("DEFAULT_EOT_TIMEOUT_MS", "5000")))

    @property
    def chunk_samples(self) -> int:
        return self.model_sample_rate * self.chunk_ms // 1000

    @property
    def auth_enabled(self) -> bool:
        return bool(self.api_keys)


settings = Settings()
