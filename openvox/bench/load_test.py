"""How many simultaneous voice-bot calls can the server voice in real time?

    python bench/load_test.py --url ws://localhost:8001 --clients 1,4,8,16 --duration 30

Each client behaves like a Pipecat bot on multi-stream-input: it streams a reply the way an LLM
does (a few characters at a time, at --cps), sends flush + close_context, "plays" the audio it
gets back in real time, pauses like a user turn (--think seconds), and starts the next reply in a
new context. Per step (number of clients) it reports:

  first audio   text start -> first audio of a reply (p50 / p95), what the caller waits for
  gaps          replies whose playback ran dry at least once although all their text had been sent
                (the server was late, not the LLM), and the total silence that caused
  server        utilization and model speed from /stats

A step passes if p95 first audio <= --max-first-ms and under 2% of replies had a gap. The test
stops at the first step that fails.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import random
import statistics
import time
import urllib.request

import websockets

REPLIES = [
    "Sure! I can help you with that. Could you tell me your order number, please?",
    "Thanks. I found your order. It shipped yesterday and should arrive by Friday afternoon.",
    "Of course. Your current plan includes unlimited calls, ten gigabytes of data, and free roaming in Europe.",
    "I'm sorry to hear that. Let me check what happened with your last payment. One moment, please.",
    "Okay, all done. Is there anything else I can help you with today?",
]


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))]


async def client(i: int, args, stop_at: float, results: list) -> None:
    url = (f"{args.url}/v1/text-to-speech/{args.voice}/multi-stream-input"
           f"?model_id=any&output_format=pcm_24000&auto_mode=true")
    headers = {"xi-api-key": args.key} if args.key else {}
    rng = random.Random(i)
    async with websockets.connect(url, max_size=1 << 24, additional_headers=headers) as ws:
        n = 0
        await asyncio.sleep(rng.uniform(0, args.think))  # don't all start at once
        while time.perf_counter() < stop_at:
            n += 1
            ctx = f"c{i}-{n}"
            text = rng.choice(REPLIES)
            t0 = time.perf_counter()

            text_done = [float("inf")]

            async def send_text():
                await ws.send(json.dumps({"text": " ", "context_id": ctx}))
                for k in range(0, len(text), 4):
                    await ws.send(json.dumps({"text": text[k:k + 4], "context_id": ctx}))
                    await asyncio.sleep(4 / args.cps)
                await ws.send(json.dumps({"context_id": ctx, "flush": True}))
                await ws.send(json.dumps({"context_id": ctx, "close_context": True}))
                text_done[0] = time.perf_counter()

            sender = asyncio.create_task(send_text())
            first, play_end, gap_s, gaps, audio_s = None, None, 0.0, 0, 0.0
            while True:
                m = json.loads(await ws.recv())
                if m.get("contextId") != ctx:
                    continue
                if m.get("audio"):
                    now = time.perf_counter()
                    secs = len(base64.b64decode(m["audio"])) / 2 / 24000
                    if first is None:
                        first, play_end = now - t0, now
                    elif now > play_end + 0.02 and text_done[0] < play_end:
                        # the listener heard silence although all the text was there: the server was late
                        # (silence while the LLM is still typing is the LLM's, not counted)
                        gaps += 1
                        gap_s += now - play_end
                    play_end = max(play_end, now) + secs
                    audio_s += secs
                if m.get("isFinal"):
                    break
                if m.get("error"):
                    results.append({"error": m["error"]})
                    break
            await sender
            results.append({"first": first, "gaps": gaps, "gap_s": gap_s, "audio_s": audio_s})
            # wait for playback to finish, then the "user" talks
            await asyncio.sleep(max(0.0, (play_end or 0) - time.perf_counter()) + rng.uniform(0.5, args.think))
        await ws.send(json.dumps({"close_socket": True}))


def stats(url: str, key: str) -> dict:
    try:
        req = urllib.request.Request(url.replace("ws", "http", 1) + "/stats", headers={"xi-api-key": key} if key else {})
        with urllib.request.urlopen(req, timeout=5) as r:  # noqa: S310 - the server under test
            return json.loads(r.read())
    except Exception:  # noqa: BLE001
        return {}


async def step(n: int, args) -> bool:
    results: list = []
    stop_at = time.perf_counter() + args.duration
    await asyncio.gather(*(client(i, args, stop_at, results) for i in range(n)), return_exceptions=False)
    errors = [r for r in results if "error" in r]
    ok_r = [r for r in results if "error" not in r and r["first"] is not None]
    firsts = [r["first"] * 1000 for r in ok_r]
    gapped = sum(1 for r in ok_r if r["gaps"])
    s = stats(args.url, args.key)
    p50, p95 = pct(firsts, 50), pct(firsts, 95)
    gap_rate = gapped / max(1, len(ok_r))
    passed = bool(ok_r) and not errors and p95 <= args.max_first_ms and gap_rate < 0.02
    print(f"{n:3d} clients: {len(ok_r):4d} replies | first audio p50 {p50:6.0f} ms p95 {p95:6.0f} ms | "
          f"gaps {gapped} ({gap_rate:.1%}, {sum(r['gap_s'] for r in ok_r):.1f} s) | errors {len(errors)} | "
          f"server util {s.get('utilization', '-')} rtf p50 {s.get('rtf', {}).get('p50', '-')} | "
          f"{'PASS' if passed else 'FAIL'}", flush=True)
    return passed


async def main(args) -> None:
    for n in [int(x) for x in args.clients.split(",")]:
        if not await step(n, args):
            break


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="ws://localhost:8001")
    ap.add_argument("--voice", default="af_heart")
    ap.add_argument("--key", default="")
    ap.add_argument("--clients", default="1,4,8,16,32")
    ap.add_argument("--duration", type=float, default=30.0, help="seconds per step")
    ap.add_argument("--cps", type=float, default=60.0, help="LLM output speed, characters per second")
    ap.add_argument("--think", type=float, default=2.0, help="max pause between replies (the user's turn)")
    ap.add_argument("--max-first-ms", type=float, default=1000.0)
    asyncio.run(main(ap.parse_args()))
