"""End-of-turn latency on real recordings, live against a running server.

    python bench/eot_bench.py rec1.wav rec2.wav ... --url ws://localhost:8000 [--json out.json]

Every file is streamed at real-time pace in 20 ms packets, all files at once (one connection
each). For each EndOfTurn it reports how long after the speech actually stopped it arrived:

  audio sent when EndOfTurn arrived − end of this turn's speech (the last 20 ms frame with
  speech up to the turn's last word; not later speech, the next sentence may have started)

"Speech" = level 15 dB over the file's own background noise and above -50 dBFS (mic recordings
have very different noise floors). The transcripts are printed too, so a change that cuts a
sentence in two or merges two shows up when you compare runs.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time

import numpy as np
import soundfile as sf
import websockets

SR = 16000
PACKET = SR // 50
HEADERS: dict = {}


def speech_ends(audio: np.ndarray) -> np.ndarray:
    n = len(audio) // PACKET
    fr = audio[: n * PACKET].reshape(n, PACKET)
    db = 20 * np.log10(np.sqrt((fr ** 2).mean(axis=1)) + 1e-9)
    floor = np.percentile(db, 10)
    loud = db > max(floor + 15, -50)
    return (np.nonzero(loud)[0] + 1) * PACKET / SR


async def run_file(url: str, path: str, eot: float, eager) -> list[dict]:
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    assert sr == SR, f"{path}: need 16 kHz"
    speech = speech_ends(audio)
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    q = f"{url}/v2/listen?encoding=linear16&sample_rate={SR}&eot_threshold={eot}"
    if eager is not None:
        q += f"&eager_eot_threshold={eager}"
    out, sent = [], 0
    async with websockets.connect(q, max_size=None, open_timeout=20, additional_headers=HEADERS) as ws:
        t0 = time.perf_counter()

        async def send():
            nonlocal sent
            for i in range(0, len(pcm), PACKET):
                await ws.send(pcm[i: i + PACKET].tobytes())
                sent = i + PACKET
                await asyncio.sleep(max(0.0, sent / SR - (time.perf_counter() - t0)))
            await ws.send(json.dumps({"type": "CloseStream"}))

        sender = asyncio.create_task(send())
        async for raw in ws:
            m = json.loads(raw)
            if m.get("type") != "TurnInfo" or m.get("event") != "EndOfTurn" or sender.done():
                continue
            now = min(sent, len(pcm)) / SR
            words = m.get("words") or []
            upto = min(now, words[-1]["end"] + 0.1) if words else now
            k = np.searchsorted(speech, upto, side="right")
            out.append({"file": path, "at": round(now, 2), "trigger": m.get("trigger"),
                        "lag_ms": round(1000 * (now - speech[k - 1])) if k else None,
                        "conf": m.get("end_of_turn_confidence"), "transcript": m.get("transcript")})
        await sender
    return out


async def main_async(args) -> list[dict]:
    res = await asyncio.gather(*(run_file(args.url, p, args.eot, args.eager) for p in args.wav))
    return [t for r in res for t in r]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("wav", nargs="+")
    ap.add_argument("--url", default="ws://localhost:8000")
    ap.add_argument("--key", default=os.getenv("OPENFLUX_API_KEY", ""),
                    help="API key when the server has keys set (default: $OPENFLUX_API_KEY)")
    ap.add_argument("--eot", type=float, default=0.7)
    ap.add_argument("--eager", type=float, default=None)
    ap.add_argument("--json")
    args = ap.parse_args()
    if args.key:
        HEADERS["Authorization"] = f"Token {args.key}"
    turns = asyncio.run(main_async(args))
    for t in turns:
        print(f"{t['file'][-22:]:>22} {t['at']:6.2f}s {str(t['lag_ms']):>5} ms  {t['trigger']:13s} {t['transcript']!r}")
    lags = [t["lag_ms"] for t in turns if t["lag_ms"] is not None]
    model = [t["lag_ms"] for t in turns if t["lag_ms"] is not None and t["trigger"] == "model"]
    if lags:
        print(f"{len(turns)} turns; end of turn after speech stops: p50 {np.percentile(lags, 50):.0f} ms, "
              f"p95 {np.percentile(lags, 95):.0f} ms, max {max(lags)} ms; "
              f"confident (trigger model) p50 {np.percentile(model, 50) if model else float('nan'):.0f} ms")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(turns, f, indent=1)


if __name__ == "__main__":
    main()
