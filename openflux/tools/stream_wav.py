"""Stream a WAV through the Phase 1 engine and print turns as the EOU model ends them.

    python tools/stream_wav.py tests/data/two_turns.wav [--packet-ms 20] [--realtime] [--trace]

Prints each turn's Nemotron transcript when <EOU> fires, plus step timing. --trace prints
the per-step end-of-turn probability.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from openflux.config import Settings  # noqa: E402
from openflux.engine.models import load_all  # noqa: E402
from openflux.engine.stream import Engine  # noqa: E402


def main() -> None:
    s = Settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--packet-ms", type=int, default=20)
    ap.add_argument("--realtime", action="store_true", help="sleep between packets like a live mic")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--device", default=s.device)
    args = ap.parse_args()

    audio, sr = sf.read(args.wav, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    engine = Engine(load_all(s.asr_model, s.eou_model, args.device, list(s.asr_att_context)))
    if sr != engine.sample_rate:
        sys.exit(f"{args.wav}: sample rate {sr}, need {engine.sample_rate} (resampling lands in Phase 3)")

    stream = engine.new_stream()
    packet = sr * args.packet_ms // 1000
    turn_tokens: list[int] = []
    turns: list[str] = []
    step_ms: list[float] = []
    t_start = time.perf_counter()

    def handle(ticks, t_audio: float) -> None:
        for tick in ticks:
            turn_tokens.extend(tick.asr.tokens)
            if args.trace:
                print(f"  t={tick.asr.frame_start * engine.frame_seconds:6.2f}s logp_eou={tick.logp_eou:7.1f} "
                      f"+{engine.detokenize(tick.asr.tokens)!r}")
            if tick.eou_emitted or tick.eob_emitted:
                text = engine.detokenize(turn_tokens)
                kind = "EOU" if tick.eou_emitted else "EOB"
                print(f"[{kind} at audio {t_audio:6.2f}s] turn {len(turns)}: {text!r}")
                turns.append(text)
                turn_tokens.clear()

    for i in range(0, len(audio), packet):
        t0 = time.perf_counter()
        ticks = stream.feed(audio[i: i + packet])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if ticks:
            step_ms.append((time.perf_counter() - t0) * 1000 / len(ticks))
        handle(ticks, (i + packet) / sr)
        if args.realtime:
            time.sleep(max(0.0, (i + packet) / sr - (time.perf_counter() - t_start)))

    handle(stream.finish(), len(audio) / sr)
    if turn_tokens:
        text = engine.detokenize(turn_tokens)
        print(f"[end of stream] turn {len(turns)} (no EOU): {text!r}")
        turns.append(text)

    warm = step_ms[2:] or step_ms
    print(f"\nFULL: {' '.join(t for t in turns if t)!r}")
    print(f"steps={len(step_ms)} mean={sum(warm) / max(1, len(warm)):.1f}ms (both models, per 160 ms of audio) "
          f"max={max(warm, default=0):.1f}ms")


if __name__ == "__main__":
    main()
