"""Stream a WAV to /v2/listen and print the Flux-style turn events.

    python tools/listen.py tests/data/three_turns.wav [--realtime] [--updates]
        [--eot-threshold 0.9] [--eager 0.6] [--timeout-ms 5000] [--url ws://localhost:8000/v2/listen]
        [--expect-turns 3]

Prints StartOfTurn / EagerEndOfTurn / TurnResumed / EndOfTurn as they arrive (with audio
time and confidence) and a summary. --expect-turns makes it exit non-zero on a mismatch.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from urllib.parse import urlencode

import numpy as np
import soundfile as sf
import websockets


async def run(args) -> list[dict]:
    audio, sr = sf.read(args.wav, dtype="int16")
    if audio.ndim > 1:
        audio = audio.mean(axis=1).astype(np.int16)
    query = {"encoding": "linear16", "sample_rate": sr, "eot_threshold": args.eot_threshold,
             "eot_timeout_ms": args.timeout_ms}
    if args.eager is not None:
        query["eager_eot_threshold"] = args.eager
    url = f"{args.url}?{urlencode(query)}"
    packet = sr * 20 // 1000
    ends: list[dict] = []
    t0 = time.perf_counter()

    headers = {"Authorization": f"Token {args.key}"} if args.key else {}
    async with websockets.connect(url, max_size=None, additional_headers=headers) as ws:
        async def send():
            for i in range(0, len(audio), packet):
                await ws.send(audio[i: i + packet].tobytes())
                if args.realtime:
                    await asyncio.sleep(max(0.0, (i + packet) / sr - (time.perf_counter() - t0)))
            await ws.send(json.dumps({"type": "CloseStream"}))

        sender = asyncio.create_task(send())
        async for raw in ws:
            m = json.loads(raw)
            if m["type"] != "TurnInfo":
                print(f"  {m['type']}: {json.dumps({k: v for k, v in m.items() if k not in ('type', 'request_id')})}")
                continue
            ev = m["event"]
            if ev == "Update" and not args.updates:
                continue
            extra = f" trigger={m['trigger']}" if "trigger" in m else ""
            print(f"  [{m['audio_window_end']:6.2f}s] turn {m['turn_index']} {ev:15s} "
                  f"conf={m['end_of_turn_confidence']:.2f}{extra}  {m['transcript']!r}")
            if ev == "EndOfTurn":
                ends.append(m)
        await sender
    return ends


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--url", default="ws://localhost:8000/v2/listen")
    ap.add_argument("--key", default=os.getenv("OPENFLUX_API_KEY", ""),
                    help="API key when the server has keys set (default: $OPENFLUX_API_KEY)")
    ap.add_argument("--realtime", action="store_true")
    ap.add_argument("--updates", action="store_true", help="also print Update events")
    ap.add_argument("--eot-threshold", type=float, default=0.7)
    ap.add_argument("--eager", type=float, default=None)
    ap.add_argument("--timeout-ms", type=int, default=5000)
    ap.add_argument("--expect-turns", type=int, default=None)
    args = ap.parse_args()

    ends = asyncio.run(run(args))
    print(f"\n{len(ends)} turns:")
    for e in ends:
        print(f"  {e['turn_index']}: {e['transcript']!r}  ({e['audio_window_start']:.2f}-{e['audio_window_end']:.2f}s,"
              f" trigger={e.get('trigger')})")
    if args.expect_turns is not None and len(ends) != args.expect_turns:
        print(f"FAIL: expected {args.expect_turns} turns")
        sys.exit(1)


if __name__ == "__main__":
    main()
