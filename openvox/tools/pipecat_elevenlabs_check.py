"""Run Pipecat's own ElevenLabsTTSService against OpenVox and check what a voice agent gets.

Run it with the Python of a Pipecat project (pipecat-ai >= 1.6):

    <pipecat venv>/python tools/pipecat_elevenlabs_check.py --url ws://localhost:8001 \
        [--voice af_heart] [--key ...] [--wav out.wav]

The only change from a bot that uses ElevenLabs is `url`. Each turn runs the TTS part of a cascade
bot: LLM-style text frames (a few characters at a time, at --cps) -> ElevenLabsTTSService -> sink.
(One pipeline per turn: without an output transport nobody tells Pipecat the bot stopped speaking,
which it waits for between replies.) Three turns:

  1. a normal reply: every word must come back timed, then TTSStoppedFrame;
  2. a reply interrupted 0.8 s after its first audio (a user barge-in): Pipecat closes the context
     and no more audio may arrive after it;
  3. a normal reply again.

For each it prints time to first audio, audio seconds and the timed words. Exits non-zero if a
turn is missing anything a bot needs. Run the server with OPENVOX_LOG_LEVEL=DEBUG to see every
message Pipecat sends.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
import wave

from pipecat.frames.frames import (BotStoppedSpeakingFrame, EndFrame, ErrorFrame, Frame, InterruptionWorkerFrame,
                                   LLMFullResponseEndFrame, LLMFullResponseStartFrame, LLMTextFrame,
                                   TTSAudioRawFrame, TTSStartedFrame, TTSStoppedFrame, TTSTextFrame)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
from pipecat.workers.runner import WorkerRunner

TURNS = [
    ("Hi! Thanks for calling. Your order shipped on Monday and should arrive by Thursday.", 0.0),
    ("Let me read the whole policy to you. It is quite long, so bear with me. I will go through every single "
     "paragraph of it, in order, from the very first one to the very last one.", 0.8),
    ("Sure, I can help with that. What is your account number?", 0.0),
]
RATE = 24000


class Sink(FrameProcessor):
    def __init__(self, log: list):
        super().__init__(name="sink")
        self.log = log

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            self.log.append((time.perf_counter(), frame))
        await self.push_frame(frame, direction)


async def one_turn(args, text: str, interrupt_after: float) -> dict:
    log: list = []
    tts = ElevenLabsTTSService(api_key=args.key or "unused", url=args.url, sample_rate=RATE,
                               settings=ElevenLabsTTSService.Settings(voice=args.voice, model="eleven_flash_v2_5"))
    worker = PipelineWorker(Pipeline([tts, Sink(log)]),
                            params=PipelineParams(audio_out_sample_rate=RATE, enable_metrics=True))
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    out = {"t0": 0.0, "cut": 0.0, "log": log, "note": ""}

    def seen(cls, after: float) -> bool:
        return any(ts >= after and isinstance(f, cls) for ts, f in log)

    async def wait_for(cls, after: float, timeout: float) -> bool:
        end = time.perf_counter() + timeout
        while not seen(cls, after):
            if time.perf_counter() > end:
                return False
            await asyncio.sleep(0.02)
        return True

    async def script():
        await asyncio.sleep(1.0)  # connect
        t0 = out["t0"] = time.perf_counter()
        await worker.queue_frame(LLMFullResponseStartFrame())
        for k in range(0, len(text), 4):
            await worker.queue_frame(LLMTextFrame(text[k:k + 4]))
            await asyncio.sleep(4 / args.cps)
        await worker.queue_frame(LLMFullResponseEndFrame())
        if interrupt_after:
            if await wait_for(TTSAudioRawFrame, t0, 30):
                await asyncio.sleep(interrupt_after)
                out["cut"] = time.perf_counter()
                await worker.queue_frame(InterruptionWorkerFrame(), FrameDirection.UPSTREAM)  # as a user VAD would
                await asyncio.sleep(2.0)  # any audio still arriving now would be a bug
            else:
                out["note"] = "no audio within 30 s"
        elif not await wait_for(TTSStoppedFrame, t0, 60):
            out["note"] = "no TTSStoppedFrame within 60 s"
        await worker.queue_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)  # the transport's part
        await worker.queue_frame(EndFrame())

    task = asyncio.create_task(script())
    try:
        await asyncio.wait_for(runner.run(), timeout=120)
    except asyncio.TimeoutError:
        out["note"] += " (pipeline did not end)"
    await task
    return out


async def run(args) -> int:
    ok, pcm = True, bytearray()
    for i, (text, interrupt_after) in enumerate(TURNS, 1):
        if args.no_interrupt and interrupt_after:
            continue
        r = await one_turn(args, text, interrupt_after)
        t0, cut, log = r["t0"], r["cut"], r["log"]
        audio = [(ts, f) for ts, f in log if isinstance(f, TTSAudioRawFrame)]
        words = [f.text for _, f in log if isinstance(f, TTSTextFrame)]
        started = any(isinstance(f, TTSStartedFrame) for _, f in log)
        stopped = any(isinstance(f, TTSStoppedFrame) for _, f in log)
        errors = [f.error for _, f in log if isinstance(f, ErrorFrame)]
        secs = sum(len(f.audio) for _, f in audio) / 2 / RATE
        late = sum(len(f.audio) for ts, f in audio if cut and ts > cut + 0.1) / 2 / RATE
        if audio:
            line = (f"turn {i}: first audio {(audio[0][0] - t0) * 1000:.0f} ms after the first text, {secs:.2f} s "
                    f"audio, {len(words)} timed words, TTSStarted={started} TTSStopped={stopped}")
            if cut:
                line += f"; interrupted, audio after it: {late:.2f} s"
        else:
            line = f"turn {i}: NO AUDIO"
        print(line + (f"  [{r['note'].strip()}]" if r["note"] else ""), flush=True)
        if words:
            print("   words:", " ".join(words)[:160])
        if errors:
            print("   errors:", errors)
        pcm += b"".join(f.audio for _, f in audio)
        if (not audio or not started or errors or r["note"] or late > 0.2
                or (not cut and (not stopped or len(words) < len(text.split()) - 1))):
            ok = False
    if args.wav:
        with wave.open(args.wav, "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
            w.writeframes(bytes(pcm))
        print("audio written to", args.wav)
    print("OK" if ok else "PROBLEMS (see above)")
    return 0 if ok else 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="ws://localhost:8001")
    ap.add_argument("--voice", default="af_heart")
    ap.add_argument("--key", default="")
    ap.add_argument("--cps", type=float, default=80.0, help="LLM output speed, characters per second")
    ap.add_argument("--wav", default="")
    ap.add_argument("--no-interrupt", action="store_true", help="skip turn 2 (the barge-in)")
    sys.exit(asyncio.run(run(ap.parse_args())))


if __name__ == "__main__":
    main()
