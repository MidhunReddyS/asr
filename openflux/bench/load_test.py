"""Phase 4: N simulated real-time clients on /v2/listen, measured like a user sees it.

    python bench/load_test.py --url ws://localhost:8000 --clients 1,8,16,24,32 --duration 30

Each client streams speech (LibriSpeech clips and the turn test clips, separated by 1.2 s
of silence so turns end) at real-time pace in 20 ms packets, like a microphone, and
measures from its own clock:

  processing lag   audio sent so far − audio_window_end of each event received
                   (160 ms chunking + queue + GPU + network: how far behind the server is).
                   The model labels its 80 ms output frames up to 60 ms past the audio that
                   produced them, so the true delay is about 60 ms more (it can read negative).
  word lag         audio sent so far − end time of each new last word in a transcript
  end of turn      audio sent so far − where the speech actually stopped (last 20 ms frame
                   above -40 dBFS), on every EndOfTurn: what the user waits. (Not from the
                   words' time stamps: words flushed at the end of a turn are stamped late.)

The server's /stats is polled once a second for round time, the share of time spent in
rounds ("busy": not how full the server is, since it steps whoever is ready back to back),
mean batch size and GPU memory (whole device).

Guards (the dev laptop crashed under a much heavier load, see PLAN.md Phase 4): client
counts run in ascending order with a pause between them, and the test stops at the first
count where the server falls behind (processing-lag p95 over --stop-lag-ms) or any stream
gets an error.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import random
import statistics
import sys
import time
import urllib.request

import numpy as np
import soundfile as sf
import websockets

DATA = os.path.join(os.path.dirname(__file__), "..", "tests", "data")
SR = 16000
HEADERS: dict = {}  # Authorization, when --key is given
PACKET = SR // 50  # 20 ms


def speech_track(seconds: float, seed: int) -> np.ndarray:
    """About `seconds` of int16 speech: clips in a seed-dependent order with silence between."""
    clips = []
    for name in ("two_turns.wav", "three_turns.wav"):
        a, sr = sf.read(os.path.join(DATA, name), dtype="int16")
        assert sr == SR
        clips.append(a)
    try:
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download

        path = hf_hub_download("hf-internal-testing/librispeech_asr_dummy",
                               "clean/validation-00000-of-00001.parquet", repo_type="dataset")
        for r in pq.read_table(path).to_pylist():
            a, _ = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="int16")
            clips.append(a)
    except Exception as e:  # noqa: BLE001 - offline: the two test clips are enough
        print(f"(LibriSpeech clips unavailable: {e}; using the test clips only)")
    rng = random.Random(seed)
    gap = np.zeros(int(1.2 * SR), dtype=np.int16)
    out, n = [], 0
    while n < seconds * SR:
        c = clips[rng.randrange(len(clips))]
        out += [c, gap]
        n += len(c) + len(gap)
    return np.concatenate(out)[: int(seconds * SR)]


def speech_frames(audio: np.ndarray) -> np.ndarray:
    """End time (s) of each 20 ms frame with speech in it (RMS above -40 dBFS)."""
    n = len(audio) // PACKET
    fr = audio[: n * PACKET].astype(np.float32).reshape(n, PACKET) / 32768
    loud = np.sqrt((fr ** 2).mean(axis=1)) > 10 ** (-40 / 20)
    return (np.nonzero(loud)[0] + 1) * PACKET / SR


def pct(xs, q):
    return float(np.percentile(xs, q)) if xs else float("nan")


async def client(url: str, audio: np.ndarray, start_delay: float, eot_threshold: float) -> dict:
    await asyncio.sleep(start_delay)
    res = {"proc": [], "word": [], "eot": [], "errors": [], "events": 0, "turns": 0}
    sent = 0
    speech = speech_frames(audio)
    q = f"{url}/v2/listen?encoding=linear16&sample_rate={SR}&eot_threshold={eot_threshold}"
    try:
        async with websockets.connect(q, max_size=None, open_timeout=20, additional_headers=HEADERS) as ws:
            t0 = time.perf_counter()

            async def send():
                nonlocal sent
                for i in range(0, len(audio), PACKET):
                    await ws.send(audio[i: i + PACKET].tobytes())
                    sent = i + PACKET
                    await asyncio.sleep(max(0.0, sent / SR - (time.perf_counter() - t0)))
                await ws.send(json.dumps({"type": "CloseStream"}))

            sender = asyncio.create_task(send())
            last_end = None
            async for raw in ws:
                m = json.loads(raw)
                if m["type"] == "Error":
                    res["errors"].append(f'{m["code"]}: {m["description"]}')
                    continue
                if m["type"] != "TurnInfo":
                    continue
                if sender.done():  # after CloseStream the flush is not live audio any more
                    continue
                now_audio = min(sent, len(audio)) / SR
                res["events"] += 1
                res["proc"].append(1000 * (now_audio - m["audio_window_end"]))
                words = m.get("words") or []
                if words and words[-1]["end"] != last_end:
                    last_end = words[-1]["end"]
                    res["word"].append(1000 * (now_audio - last_end))
                if m["event"] == "EndOfTurn":
                    res["turns"] += 1
                    k = np.searchsorted(speech, now_audio, side="right")
                    if k:
                        res["eot"].append(1000 * (now_audio - speech[k - 1]))
                    last_end = None
            await sender
    except Exception as e:  # noqa: BLE001 - report, don't crash the whole run
        res["errors"].append(f"{type(e).__name__}: {e}")
    return res


async def poll_stats(http: str, out: list, stop: asyncio.Event) -> None:
    while not stop.is_set():
        try:
            req = urllib.request.Request(f"{http}/stats", headers=HEADERS)
            body = await asyncio.to_thread(lambda: json.load(urllib.request.urlopen(req, timeout=2)))
            if body.get("ready"):
                out.append(body)
        except Exception:  # noqa: BLE001
            pass
        try:
            await asyncio.wait_for(stop.wait(), 1.0)
        except asyncio.TimeoutError:
            pass


async def run_level(url: str, n: int, duration: float, eot: float) -> dict:
    http = url.replace("ws://", "http://").replace("wss://", "https://")
    tracks = [speech_track(duration, seed=k) for k in range(n)]
    stats: list = []
    stop = asyncio.Event()
    poller = asyncio.create_task(poll_stats(http, stats, stop))
    t0 = time.perf_counter()
    # Starts spread over one step, so clients are not all at the same phase.
    results = await asyncio.gather(*(client(url, tracks[k], random.uniform(0, 1.0), eot) for k in range(n)))
    wall = time.perf_counter() - t0
    stop.set()
    await poller
    allv = lambda key: [v for r in results for v in r[key]]  # noqa: E731
    busy = [s["streams"] for s in stats if s["streams"]["active"] >= max(1, n // 2)]
    gpu = [s["gpu"]["used_mb"] for s in stats if s.get("gpu")]
    return {
        "clients": n, "wall": wall, "errors": [e for r in results for e in r["errors"]],
        "proc": allv("proc"), "word": allv("word"), "eot": allv("eot"),
        "turns": sum(r["turns"] for r in results),
        # Typical 5 s window (median over polls), and the worst window (includes the burst of
        # first chunks when all clients connect at once; first chunks run without CUDA graphs).
        "round_p50": statistics.median([s["recent_p50_round_ms"] for s in busy]) if busy else float("nan"),
        "round_p95": statistics.median([s["recent_p95_round_ms"] for s in busy]) if busy else float("nan"),
        "round_worst_p95": max((s["recent_p95_round_ms"] for s in busy), default=float("nan")),
        "busy": max((s["busy"] for s in busy), default=float("nan")),
        "batch": max((s["recent_mean_batch_size"] for s in busy), default=float("nan")),
        "gpu_mb": max(gpu, default=0),
        "dropped": stats[-1]["streams"]["dropped_lagging"] if stats else 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://localhost:8000", help="server base URL (ws:// or wss://)")
    ap.add_argument("--key", default=os.getenv("OPENFLUX_API_KEY", ""),
                    help="API key when the server has keys set (default: $OPENFLUX_API_KEY)")
    ap.add_argument("--clients", default="1,8,16", help="comma-separated client counts, run in ascending order")
    ap.add_argument("--duration", type=float, default=30, help="seconds of audio per client")
    ap.add_argument("--eot-threshold", type=float, default=0.7)
    ap.add_argument("--stop-lag-ms", type=float, default=1000,
                    help="stop once processing-lag p95 exceeds this (the server is falling behind)")
    ap.add_argument("--pause", type=float, default=5, help="seconds to idle between client counts")
    ap.add_argument("--json", help="also write the results here")
    args = ap.parse_args()

    levels = sorted(int(x) for x in args.clients.split(","))
    print(f"{args.duration:.0f} s of real-time audio per client; lags in ms (p50 / p95)")
    print(f"{'clients':>7} {'proc lag':>13} {'word lag':>13} {'end of turn':>13} {'round p50/p95/worst':>20} "
          f"{'busy':>5} {'batch':>6} {'GPU MB':>7} {'errors':>6}")
    rows = []
    for i, n in enumerate(levels):
        if i:
            time.sleep(args.pause)
        if args.key:
            HEADERS["Authorization"] = f"Token {args.key}"
        r = asyncio.run(run_level(args.url, n, args.duration, args.eot_threshold))
        rows.append({k: v for k, v in r.items() if k not in ("proc", "word", "eot")} | {
            "proc_p50": pct(r["proc"], 50), "proc_p95": pct(r["proc"], 95),
            "word_p50": pct(r["word"], 50), "word_p95": pct(r["word"], 95),
            "eot_p50": pct(r["eot"], 50), "eot_p95": pct(r["eot"], 95)})
        x = rows[-1]
        print(f"{n:>7} {x['proc_p50']:>6.0f}/{x['proc_p95']:<6.0f} {x['word_p50']:>6.0f}/{x['word_p95']:<6.0f} "
              f"{x['eot_p50']:>6.0f}/{x['eot_p95']:<6.0f} {x['round_p50']:>6.0f}/{x['round_p95']:.0f}/{x['round_worst_p95']:<6.0f} "
              f"{x['busy']:>5.2f} {x['batch']:>6.1f} {x['gpu_mb']:>7.0f} {len(r['errors']):>6}", flush=True)
        for e in sorted(set(r["errors"]))[:5]:
            print(f"        error: {e}")
        if r["errors"] or r["dropped"]:
            print("errors or dropped streams: not trying more clients")
            break
        if x["proc_p95"] > args.stop_lag_ms:
            print(f"processing-lag p95 {x['proc_p95']:.0f} ms > --stop-lag-ms: the server is behind; stopping")
            break
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f, indent=1)
    sys.exit(1 if any(r["errors"] for r in rows) else 0)


if __name__ == "__main__":
    main()
