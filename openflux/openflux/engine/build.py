"""Build the engine from settings: STT adapter + Silero VAD + Smart Turn (server, tools, tests)."""

from __future__ import annotations

import logging
import os
from typing import Optional

log = logging.getLogger(__name__)


def build_engine(s, stt=None, warm_up_to: Optional[int] = None, smart_turn: Optional[bool] = None):
    """Blocking: loads models. `stt` reuses an already loaded adapter; `warm_up_to` prepares
    batches of up to that many streams (CUDA graphs); `smart_turn` overrides s.smart_turn."""
    from openflux.engine.smart_turn import SmartTurn
    from openflux.engine.stream import Engine, TurnSignalConfig
    from openflux.engine.vad import SileroVAD
    from openflux.stt import load_stt

    stt = stt or load_stt(s)
    use_st = s.smart_turn if smart_turn is None else smart_turn
    start = getattr(s, "start_vad_model", "")
    if start and not os.path.exists(start):
        log.warning("start-of-speech VAD model %s not found; the main VAD decides starts too", start)
        start = ""
    engine = Engine(stt, vad=SileroVAD(), smart_turn=SmartTurn(s.smart_turn_model) if use_st else None,
                    turn_cfg=TurnSignalConfig(stop_s=s.turn_stop_ms / 1000),
                    start_vad=SileroVAD(start) if start else None)
    if warm_up_to:
        engine.warm_up(warm_up_to)
    return engine
