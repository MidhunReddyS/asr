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
    # Model step precision: fp32, bf16 or fp16 (autocast; caches stay fp32). See PLAN.md Phase 4.
    precision: str = field(default_factory=lambda: _env("PRECISION", "fp32"))
    # Most streams stepped together in one batch (bigger rounds are split into several batches).
    max_batch: int = field(default_factory=lambda: int(_env("MAX_BATCH", "64")))
    # Run the encoders' steady-state step as CUDA graphs (fp32 on CUDA only; same output, much less
    # launch overhead). Graphs for batches up to min(MAX_BATCH, MAX_SESSIONS) are captured at start.
    cuda_graphs: bool = field(default_factory=lambda: _env("CUDA_GRAPHS", "1") not in ("0", "false", "no"))
    # Set to 0 to start the API without models (unit tests, protocol work on a laptop).
    load_models: bool = field(default_factory=lambda: _env("LOAD_MODELS", "1") not in ("0", "false", "no"))

    # Audio the engine runs on internally. Client audio is converted to this.
    model_sample_rate: int = 16000

    max_sessions: int = field(default_factory=lambda: int(_env("MAX_SESSIONS", "32")))
    # Close a stream whose unprocessed audio exceeds this (the GPU can't keep up with it).
    max_backlog_seconds: float = field(default_factory=lambda: float(_env("MAX_BACKLOG_SECONDS", "5")))
    # /debug/stream: raw per-step engine output. Development only; off unless enabled.
    debug_endpoints: bool = field(default_factory=lambda: _env("DEBUG_ENDPOINTS", "0") in ("1", "true", "yes"))
    api_keys: frozenset[str] = field(
        default_factory=lambda: frozenset(k.strip() for k in _env("API_KEYS", "").split(",") if k.strip())
    )

    # Defaults for per-connection turn parameters (clients can override via query string).
    default_eot_threshold: float = field(default_factory=lambda: float(_env("DEFAULT_EOT_THRESHOLD", "0.7")))
    default_eot_timeout_ms: int = field(default_factory=lambda: int(_env("DEFAULT_EOT_TIMEOUT_MS", "5000")))
    # End-of-turn confidence (openflux.turn): value when the EOU model emits <EOU>, and how many
    # seconds of continued silence it takes to rise to 1.0. Calibrated properly in Phase 6.
    eou_confidence: float = field(default_factory=lambda: float(_env("EOU_CONFIDENCE", "0.6")))
    eou_ramp_seconds: float = field(default_factory=lambda: float(_env("EOU_RAMP_SECONDS", "1.0")))

    @property
    def auth_enabled(self) -> bool:
        return bool(self.api_keys)


settings = Settings()
