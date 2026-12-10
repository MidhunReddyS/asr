"""Run Pipecat's own DeepgramFluxSTTService against OpenFlux and check what a voice agent sees.

Run it with the Python of a Pipecat project (pipecat-ai >= 1.12; numpy and soundfile come
with it):

    <pipecat venv>/python tools/pipecat_flux_check.py tests/data/two_turns.wav \
        --url ws://localhost:8000/v2/listen [--key ...] [--eager] [--rate 8000] [--json out.json]

The pipeline is the STT part of a cascade bot:

    audio (WAV, real-time 20 ms frames) -> DeepgramFluxSTTService(url=OpenFlux)
        -> LLM user aggregator (the strategies Flux recommends) -> sink

and the audio keeps flowing as silence after the file ends, as a live transport does. For every
turn it reports what Pipecat produced: the user-started/stopped frames, the final
TranscriptionFrame, the LLMContextFrame the aggregator hands the LLM, the STT usage metrics,
and how long after the speech actually stopped the turn ended (same voice measure as
bench/eot_bench.py). Exits non-zero if a turn is missing anything a bot needs.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
from pipecat.frames.frames import (EndFrame, ErrorFrame, Frame, InputAudioRawFrame, InterimTranscriptionFrame,
                                   LLMContextFrame, MetricsFrame, TranscriptionFrame, UserStartedSpeakingFrame,
                                   UserStoppedSpeakingFrame)
from pipecat.metrics.metrics import STTUsageMetricsData
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService
from pipecat.workers.runner import WorkerRunner

PACKET_S = 0.02


def speech_ends(audio: np.ndarray, sr: int) -> np.ndarray:
    """End times (s) of 20 ms frames with speech: 15 dB over the file's noise floor, > -50 dBFS."""
    p = int(sr * PACKET_S)
    n = len(audio) // p
    db = 20 * np.log10(np.sqrt((audio[: n * p].reshape(n, p) ** 2).mean(axis=1)) + 1e-9)
    loud = db > max(np.percentile(db, 10) + 15, -50)
    return (np.nonzero(loud)[0] + 1) * PACKET_S


def speech_onsets(ends: np.ndarray, gap: float = 0.3) -> np.ndarray:
    """Start times of speech runs (speech after >= `gap` s of quiet)."""
    starts = ends - PACKET_S
    keep = np.concatenate([[True], np.diff(starts) > gap]) if len(starts) else np.array([], bool)
    return starts[keep]


class Tap(FrameProcessor):
    """Records the frames passing one point of the pipeline, stamped in seconds of audio sent."""

    def __init__(self, name: str, clock, log: list):
        super().__init__(name=name)
        self._clock, self._log = clock, log

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM and not isinstance(frame, InputAudioRawFrame):
            self._log.append((self._clock(), self.name, frame))
        await self.push_frame(frame, direction)


async def run(args) -> dict:
    audio, sr = sf.read(args.wav, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    rate = args.rate or sr
    if rate != sr:  # what a telephony / 8 kHz pipeline would hand the STT
        import soxr
        audio = soxr.resample(audio, sr, rate)
    speech = speech_ends(audio, rate)
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    p = int(rate * PACKET_S)

    sent = 0  # samples handed to the pipeline
    clock = lambda: sent / rate  # noqa: E731
    log: list = []
    events: list = []

    stt = DeepgramFluxSTTService(
        api_key=args.key or "unused", url=args.url, enable_eager_end_of_turn=args.eager,
        settings=DeepgramFluxSTTService.Settings(eot_threshold=args.eot))
    for name in ("on_connected", "on_start_of_turn", "on_end_of_turn", "on_eager_end_of_turn",
                 "on_turn_resumed", "on_connection_error"):
        stt.event_handler(name)(lambda svc, *a, _n=name: events.append((clock(), _n, a)))
    connected = asyncio.Event()
    stt.event_handler("on_connected")(lambda svc: connected.set())

    context = LLMContext()
    user_agg, _assistant_agg = LLMContextAggregatorPair(context)
    worker = PipelineWorker(
        Pipeline([stt, Tap("stt", clock, log), user_agg, Tap("bot", clock, log)]),
        params=PipelineParams(audio_in_sample_rate=rate, enable_metrics=True, enable_usage_metrics=True))
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)

    async def feed():
        nonlocal sent
        await asyncio.wait_for(connected.wait(), 20)
        silence = np.zeros(int(rate * args.tail), np.int16)
        stream = np.concatenate([pcm, silence])
        t0 = time.perf_counter()
        for i in range(0, len(stream), p):
            chunk = stream[i: i + p]
            await worker.queue_frame(InputAudioRawFrame(audio=chunk.tobytes(), sample_rate=rate, num_channels=1))
            sent = i + len(chunk)
            await asyncio.sleep(max(0.0, sent / rate - (time.perf_counter() - t0)))
        await worker.queue_frame(EndFrame())

    feeder = asyncio.create_task(feed())
    await runner.run()
    await feeder
    return report(args, log, events, speech, len(pcm) / rate)


def report(args, log, events, speech, duration) -> dict:
    turns, cur, usage, errors = [], None, [], []
    for t, where, f in log:
        if where == "stt" and isinstance(f, ErrorFrame):
            errors.append(f.error)
        elif where == "stt" and isinstance(f, MetricsFrame):
            usage += [d.value.audio_seconds for d in f.data if isinstance(d, STTUsageMetricsData)]
        elif where == "bot" and isinstance(f, UserStartedSpeakingFrame):
            cur = {"started": t, "interims": 0}
            turns.append(cur)
        elif cur is None:
            continue
        elif where == "stt" and isinstance(f, InterimTranscriptionFrame):
            cur["interims"] += 1
        elif where == "stt" and isinstance(f, TranscriptionFrame):
            cur["final_at"], cur["transcript"], cur["finalized"] = t, f.text, f.finalized
            words = (f.result or {}).get("words") or []
            cur["last_word_end"] = words[-1]["end"] if words else None
        elif where == "bot" and isinstance(f, UserStoppedSpeakingFrame):
            cur["stopped"] = t
        elif where == "bot" and isinstance(f, LLMContextFrame):
            msgs = f.context.get_messages()
            cur["llm_got"] = msgs[-1].get("content") if msgs else None

    for tr in turns:
        end = tr.get("stopped")
        if end is not None and tr.get("last_word_end") is not None:
            upto = min(end, tr["last_word_end"] + 0.1)
            k = np.searchsorted(speech, upto, side="right")
            tr["eot_ms"] = round(1000 * (end - speech[k - 1])) if k else None
        tr["ok"] = bool(tr.get("transcript") and tr.get("finalized") and end is not None and tr.get("llm_got"))

    onsets = speech_onsets(speech)
    eager_at = [t for t, n, _ in events if n == "on_eager_end_of_turn"]
    for tr in turns:
        # barge-in speed: speech start -> StartOfTurn (the onset this turn began with)
        k = np.searchsorted(onsets, tr["started"], side="right")
        tr["start_ms"] = round(1000 * (tr["started"] - onsets[k - 1])) if k else None
        if "stopped" in tr:
            ea = [t for t in eager_at if tr["started"] <= t <= tr["stopped"]]
            tr["eager_lead_ms"] = round(1000 * (tr["stopped"] - ea[0])) if ea else None

    names = [n for _, n, _ in events]
    out = {"file": args.wav, "duration_s": round(duration, 2), "rate": args.rate, "eager": args.eager,
           "turns": turns, "events": {n: names.count(n) for n in sorted(set(names))},
           "usage_audio_s": round(sum(usage), 2), "errors": errors}
    print(f"\n{args.wav}  ({duration:.1f} s at {args.rate or 'file'} Hz, eager={args.eager})")
    for i, tr in enumerate(turns):
        print(f"  turn {i}: {'OK ' if tr['ok'] else 'BAD'} started {tr['started']:.2f}s  stopped "
              f"{tr.get('stopped', float('nan')):.2f}s  start {tr.get('start_ms')} ms  end of turn "
              f"{tr.get('eot_ms')} ms  eager lead {tr.get('eager_lead_ms')} ms  interims {tr['interims']}\n           {tr.get('transcript')!r}")
    print(f"  service events: {out['events']}")
    print(f"  STT usage metrics: {out['usage_audio_s']} s of audio reported  errors: {errors or 'none'}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wav")
    ap.add_argument("--url", default="ws://localhost:8000/v2/listen")
    ap.add_argument("--key", default=os.environ.get("OPENFLUX_API_KEY"))
    ap.add_argument("--eot", type=float, default=0.7)
    ap.add_argument("--eager", action="store_true", help="enable_eager_end_of_turn=True")
    ap.add_argument("--rate", type=int, default=None, help="resample to this rate first (e.g. 8000)")
    ap.add_argument("--tail", type=float, default=2.0, help="seconds of silence after the file")
    ap.add_argument("--json")
    args = ap.parse_args()
    out = asyncio.run(run(args))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1, default=str)
    sys.exit(0 if out["turns"] and all(t["ok"] for t in out["turns"]) and not out["errors"] else 1)


if __name__ == "__main__":
    main()
