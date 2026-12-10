"""Run a recording through the engine and the TurnManager, deterministically (tools, tests, eval).

Like the server, but in one thread and as fast as possible: after every step, a pending
Smart Turn verdict is waited for and delivered before the next step. So results depend only
on the audio, not on timing, and audio times are exact. (Live, a verdict arrives ~50-80 ms
of compute later; `latency` in the eval adds that separately.)
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from openflux.turn import ConfidenceConfig, TickIn, TurnEventOut, TurnManager, TurnParams


@dataclass
class Replay:
    events: list[TurnEventOut] = field(default_factory=list)
    ticks: list = field(default_factory=list)
    signals: list = field(default_factory=list)  # (audio time delivered, TurnSignal)

    @property
    def ends(self) -> list[TurnEventOut]:
        return [e for e in self.events if e.event == "EndOfTurn"]


def replay(engine, audio: np.ndarray, packet_s: float = 0.02, params: Optional[TurnParams] = None,
           conf: ConfidenceConfig = ConfidenceConfig()) -> Replay:
    if getattr(engine, "can_finalize", False) and not conf.finalize:
        conf = dataclasses.replace(conf, finalize=True)  # as the /v2/listen handler does
    tm = TurnManager(params or TurnParams(), conf)
    s = engine.new_stream()
    out = Replay()
    packet = max(1, int(round(packet_s * engine.sample_rate)))

    def add(events) -> None:
        for e in events:
            out.events.append(e)
            if e.event == "EndOfTurn":
                engine.end_turn(s, e.audio_window_end)  # as the /v2/listen handler does
        if tm.take_finalize_request():  # flush the STT now (live: in the next scheduler round)
            (tick,) = engine.finalize_streams([s], [tm.finalize_until])
            if isinstance(tick, Exception):
                raise tick
            out.ticks.append(tick)
            u = tick.stt
            add(tm.on_tick(TickIn(start=u.start, end=u.end, pieces=list(u.pieces), eou=bool(u.eou),
                                  vad_silence_s=tick.vad_silence_s, vad_speech_s=tick.vad_speech_s, final=True)))

    def run_ready() -> None:
        while s.ready():
            tick = s.step()
            out.ticks.append(tick)
            u = tick.stt
            add(tm.on_tick(TickIn(start=u.start, end=u.end, pieces=list(u.pieces), eou=bool(u.eou),
                                  vad_silence_s=tick.vad_silence_s, vad_speech_s=tick.vad_speech_s)))
            if s._future is not None:
                s._future.result()  # wait: deterministic
            sig = engine.take_turn_signal(s)
            if sig is not None:
                out.signals.append((u.end, sig))
                add(tm.on_turn_signal(sig.p_complete, sig.pause_start, sig.audio_end))

    for i in range(0, len(audio), packet):
        s.ingest(audio[i: i + packet])
        run_ready()
    s.close_input()
    run_ready()
    out.events += tm.finish()
    return out
