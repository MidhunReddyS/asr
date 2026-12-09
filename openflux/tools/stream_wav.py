"""Stream a WAV through the engine and the TurnManager; print turn events as they happen.

    python tools/stream_wav.py tests/data/three_turns.wav [--eot 0.7] [--eager 0.5] [--trace]

Deterministic (openflux.engine.replay): Smart Turn verdicts are waited for, so times are
audio times. --trace prints every STT step (pieces, VAD silence, model end-of-utterance)
and every Smart Turn verdict.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import soundfile as sf  # noqa: E402

from openflux.config import Settings  # noqa: E402
from openflux.engine.build import build_engine  # noqa: E402
from openflux.engine.replay import replay  # noqa: E402
from openflux.listen import confidence_config  # noqa: E402
from openflux.turn import TurnParams  # noqa: E402


def main() -> None:
    s = Settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("wav", nargs="+")
    ap.add_argument("--eot", type=float, default=0.7)
    ap.add_argument("--eager", type=float, default=None)
    ap.add_argument("--trace", action="store_true")
    args = ap.parse_args()

    engine = build_engine(s)
    print(f"STT {engine.stt.info.model} ({engine.stt.info.backend}, step {engine.step_seconds * 1000:.0f} ms, "
          f"own end-of-utterance: {engine.stt.info.has_eou}); Smart Turn: {bool(engine.smart_turn)}")
    for path in args.wav:
        audio, sr = sf.read(path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != engine.sample_rate:
            sys.exit(f"{path}: sample rate {sr}, need {engine.sample_rate}")
        t0 = time.perf_counter()
        r = replay(engine, audio, params=TurnParams(eot_threshold=args.eot, eager_eot_threshold=args.eager),
                   conf=confidence_config(s))
        wall = time.perf_counter() - t0
        print(f"== {path} ({len(audio) / sr:.1f}s audio, {wall:.1f}s)")
        rows = [(e.audio_window_end, 0, e) for e in r.events if e.event != "Update"]
        if args.trace:
            rows += [(t.stt.end, 1, t) for t in r.ticks] + [(at, 2, sig) for at, sig in r.signals]
        for at, kind, x in sorted(rows, key=lambda r: (r[0], -r[1])):
            if kind == 0:
                last = x.words[-1].end if x.words else at
                lag = f"  (+{at - last:.2f}s after speech stops)" if x.event == "EndOfTurn" else ""
                print(f"  {at:6.2f}s {x.event:15s} conf={x.end_of_turn_confidence:.2f} {x.trigger or '':13s} "
                      f"{x.transcript!r}{lag}")
            elif kind == 1:
                print(f"  {at:6.2f}s   step silence={x.vad_silence_s:.2f}{' EOU' if x.stt.eou else ''} "
                      f"{[p.text for p in x.stt.pieces]}")
            else:
                print(f"  {at:6.2f}s   smart turn p={x.p_complete:.3f} (pause from {x.pause_start:.2f}s)")


if __name__ == "__main__":
    main()
