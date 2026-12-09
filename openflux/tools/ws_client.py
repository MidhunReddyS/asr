"""WebSocket client for /debug/stream.

Stream one WAV and print the turns:
    python tools/ws_client.py a.wav [--realtime]

Phase 2 exit test: run each WAV alone (reference), then all at the same time, and
check every stream gets exactly the same text pieces:
    python tools/ws_client.py a.wav b.wav c.wav d.wav e.wav --concurrency-check
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

import numpy as np
import soundfile as sf
import websockets


async def stream_wav(url: str, path: str, packet_ms: int = 20, realtime: bool = False) -> dict:
    audio, sr = sf.read(path, dtype="int16")
    if audio.ndim > 1:
        audio = audio.mean(axis=1).astype(np.int16)
    if sr != 16000:
        raise SystemExit(f"{path}: {sr} Hz; /debug/stream needs 16 kHz")
    packet = sr * packet_ms // 1000
    out = {"path": path, "tokens": [], "turns": [], "errors": [], "audio_s": len(audio) / sr}
    cur: list[str] = []
    t0 = time.perf_counter()
    async with websockets.connect(url, max_size=None) as ws:
        async def send():
            for i in range(0, len(audio), packet):
                await ws.send(audio[i: i + packet].tobytes())
                if realtime:
                    await asyncio.sleep(max(0.0, (i + packet) / sr - (time.perf_counter() - t0)))
            await ws.send(json.dumps({"type": "CloseStream"}))

        sender = asyncio.create_task(send())
        async for raw in ws:
            m = json.loads(raw)
            if m["type"] == "Tick":
                out["tokens"] += m["pieces"]
                if m["text"]:
                    cur.append(m["text"])
            elif m["type"] == "TurnSignal" and m["p_complete"] >= 0.5 and cur:
                out["turns"].append(" ".join(cur))  # Smart Turn says complete
                cur = []
            elif m["type"] == "Error":
                out["errors"].append(f'{m["code"]}: {m["description"]}')
        await sender
    if cur:
        out["turns"].append(" ".join(cur))
    out["wall_s"] = time.perf_counter() - t0
    return out


async def concurrency_check(url: str, paths: list[str], packet_ms: int, realtime: bool) -> bool:
    print(f"1) reference: {len(paths)} streams one at a time")
    ref = {}
    for p in paths:
        r = await stream_wav(url, p, packet_ms, realtime)
        ref[p] = r
        print(f"   {p}: {len(r['tokens'])} tokens, {r['audio_s']:.1f}s audio in {r['wall_s']:.1f}s "
              f"{'ERRORS ' + str(r['errors']) if r['errors'] else ''}")
    print(f"2) concurrent: all {len(paths)} at once")
    t0 = time.perf_counter()
    got = await asyncio.gather(*(stream_wav(url, p, packet_ms, realtime) for p in paths))
    wall = time.perf_counter() - t0
    ok = True
    for r in got:
        same = r["tokens"] == ref[r["path"]]["tokens"] and not r["errors"]
        ok &= same
        print(f"   {'OK  ' if same else 'DIFF'} {r['path']}: {len(r['tokens'])} tokens, {len(r['turns'])} turns "
              f"{'ERRORS ' + str(r['errors']) if r['errors'] else ''}")
        if not same:
            print(f"      ref: {' | '.join(ref[r['path']]['turns'])}\n      got: {' | '.join(r['turns'])}")
    total_audio = sum(r["audio_s"] for r in got)
    print(f"concurrent: {total_audio:.1f}s of audio in {wall:.1f}s wall -> {total_audio / wall:.2f}x real time total")
    print("PASS: every concurrent stream matches its single-stream run" if ok else "FAIL")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("wavs", nargs="+")
    ap.add_argument("--url", default="ws://localhost:8000/debug/stream")
    ap.add_argument("--packet-ms", type=int, default=20)
    ap.add_argument("--realtime", action="store_true", help="pace audio like a live microphone")
    ap.add_argument("--concurrency-check", action="store_true")
    args = ap.parse_args()

    if args.concurrency_check:
        raise SystemExit(0 if asyncio.run(concurrency_check(args.url, args.wavs, args.packet_ms, args.realtime)) else 1)
    for p in args.wavs:
        r = asyncio.run(stream_wav(args.url, p, args.packet_ms, args.realtime))
        for i, t in enumerate(r["turns"]):
            print(f"turn {i}: {t}")
        for e in r["errors"]:
            print(f"ERROR {e}")


if __name__ == "__main__":
    main()
