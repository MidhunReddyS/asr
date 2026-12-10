"""Turn-taking eval on a labelled set (bench/make_turn_set.py), live against a running server.

    python bench/turn_eval.py bench/turnset --url ws://localhost:8000 [--eot 0.7] [--eager 0.5]
                              [--concurrency 12] [--json out.json]

Every conversation is streamed at real-time pace in 20 ms packets (several at once). Each event is
placed at the audio time sent when it arrived, and scored against the labels:

  end of turn     EndOfTurn after a turn's speech ended and before the next turn: latency from the
                  end of the speech (the labelled end, exact for synthesized audio)
  false cutoff    EndOfTurn before the turn's speech ended (in practice: inside a hesitation); the
                  rest of the sentence becomes a new turn, and a bot answers half a question
  missed          no EndOfTurn before the next turn started (two turns merged)
  start           StartOfTurn after the turn's speech started (barge-in speed)
  eager           EagerEndOfTurn later withdrawn by TurnResumed (wasted LLM work) / per turn
  WER             all EndOfTurn transcripts vs all turn texts, per conversation (numbers spelled out)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import time

import numpy as np
import soundfile as sf
import websockets

PACKET_S = 0.02
HEADERS: dict = {}

_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen " \
        "sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def _num(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + _num(n % 100))
    return " ".join(_ONES[int(d)] for d in str(n))


def norm_words(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"(\d+):(\d+)", lambda m: f"{m[1]} {m[2]}", text)
    text = re.sub(r"\d+", lambda m: f" {_num(int(m[0]))} ", text)
    return re.sub(r"[^a-z' ]", " ", text.replace("-", " ")).split()


def edit_distance(a: list[str], b: list[str]) -> int:
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[len(b)]


async def run_conversation(url: str, query: str, base: str, conv: dict) -> list[tuple[float, dict]]:
    audio, sr = sf.read(os.path.join(base, conv["wav"]), dtype="int16")
    p = int(sr * PACKET_S)
    events, sent = [], 0
    async with websockets.connect(f"{url}/v2/listen?encoding=linear16&sample_rate={sr}{query}",
                                  max_size=None, open_timeout=30, additional_headers=HEADERS) as ws:
        t0 = time.perf_counter()

        async def send():
            nonlocal sent
            for i in range(0, len(audio), p):
                await ws.send(audio[i: i + p].tobytes())
                sent = i + p
                await asyncio.sleep(max(0.0, sent / sr - (time.perf_counter() - t0)))
            await ws.send(json.dumps({"type": "CloseStream"}))

        sender = asyncio.create_task(send())
        async for raw in ws:
            m = json.loads(raw)
            if m.get("type") == "TurnInfo" and m.get("event") != "Update":
                events.append((min(sent, len(audio)) / sr, m))
        await sender
    return events


def score(conv: dict, events: list[tuple[float, dict]]) -> dict:
    turns = conv["turns"]
    out = {"name": conv["name"], "turns": [], "spurious_eot": 0}
    eots = [(t, m) for t, m in events if m["event"] == "EndOfTurn"]
    for k, tr in enumerate(turns):
        nxt = turns[k + 1]["start"] if k + 1 < len(turns) else float("inf")
        inside = [(t, m) for t, m in eots if tr["start"] <= t < tr["end"]]
        after = [(t, m) for t, m in eots if tr["end"] <= t < nxt]
        starts = [t for t, m in events if m["event"] == "StartOfTurn" and tr["start"] - 0.05 <= t < tr["end"]]
        eager = [t for t, m in events if m["event"] == "EagerEndOfTurn" and tr["start"] <= t < nxt]
        resumed = [t for t, m in events if m["event"] == "TurnResumed" and tr["start"] <= t < nxt]
        r = {"text": tr["text"], "pauses": len(tr["pauses"]),
             "cutoffs": [{"at": round(t, 2), "transcript": m["transcript"],
                          "in_pause_ms": next((round(1000 * (t - a)) for a, b in tr["pauses"] if a <= t < b + 0.3), None)}
                         for t, m in inside if m.get("transcript")],
             "eot_ms": round(1000 * (after[0][0] - tr["end"])) if after else None,
             "trigger": after[0][1].get("trigger") if after else None,
             "final": after[0][1].get("transcript") if after else None,
             "start_ms": round(1000 * (starts[0] - tr["start"])) if starts else None,
             "eager": len(eager), "resumed": len(resumed)}
        out["spurious_eot"] += sum(1 for _, m in inside + after[1:] if not m.get("transcript"))
        out["turns"].append(r)
    ref = [w for tr in turns for w in norm_words(tr["text"])]
    hyp = [w for _, m in eots for w in norm_words(m.get("transcript", ""))]
    out["wer_errors"], out["wer_words"] = edit_distance(ref, hyp), len(ref)
    return out


def summarize(results: list[dict], label: str) -> dict:
    trs = [t for r in results for t in r["turns"]]
    eot = np.array([t["eot_ms"] for t in trs if t["eot_ms"] is not None])
    st = np.array([t["start_ms"] for t in trs if t["start_ms"] is not None])
    n_p = sum(t["pauses"] for t in trs)
    cut = sum(len(t["cutoffs"]) for t in trs)
    s = {"label": label, "turns": len(trs), "hesitations": n_p,
         "false_cutoffs": cut, "cutoff_turns_pct": round(100 * sum(1 for t in trs if t["cutoffs"]) / len(trs), 1),
         "cutoff_per_hesitation_pct": round(100 * cut / max(n_p, 1), 1),
         "missed": sum(1 for t in trs if t["eot_ms"] is None),
         "eot_p50": int(np.percentile(eot, 50)) if eot.size else None,
         "eot_p90": int(np.percentile(eot, 90)) if eot.size else None,
         "eot_max": int(eot.max()) if eot.size else None,
         "start_p50": int(np.percentile(st, 50)) if st.size else None,
         "start_p90": int(np.percentile(st, 90)) if st.size else None,
         "eager": sum(t["eager"] for t in trs), "resumed": sum(t["resumed"] for t in trs),
         "spurious_eot": sum(r["spurious_eot"] for r in results),
         "wer_pct": round(100 * sum(r["wer_errors"] for r in results) / max(sum(r["wer_words"] for r in results), 1), 2)}
    print(f"\n== {label}: {s['turns']} turns, {n_p} hesitations")
    print(f"   end of turn   p50 {s['eot_p50']} ms  p90 {s['eot_p90']} ms  max {s['eot_max']} ms  missed {s['missed']}")
    print(f"   false cutoffs {cut} ({s['cutoff_per_hesitation_pct']}% of hesitations, {s['cutoff_turns_pct']}% of turns)"
          f"  empty EndOfTurns {s['spurious_eot']}")
    print(f"   start of turn p50 {s['start_p50']} ms  p90 {s['start_p90']} ms   eager {s['eager']} (resumed {s['resumed']})"
          f"   WER {s['wer_pct']}%")
    return s


async def main_async(args) -> tuple[list[dict], dict]:
    with open(os.path.join(args.set, "manifest.json")) as f:
        convs = json.load(f)
    if args.limit:
        convs = convs[: args.limit]
    q = f"&eot_threshold={args.eot}" + (f"&eager_eot_threshold={args.eager}" if args.eager else "")
    q += "".join(f"&{kv}" for kv in args.param)
    sem = asyncio.Semaphore(args.concurrency)

    async def one(c):
        async with sem:
            return score(c, await run_conversation(args.url, q, args.set, c))

    results = await asyncio.gather(*(one(c) for c in convs))
    if args.verbose:
        for r in results:
            for t in r["turns"]:
                for c in t["cutoffs"]:
                    print(f"   CUTOFF {r['name']}: {c['transcript']!r} | {t['text']!r} (pause +{c['in_pause_ms']} ms)")
                if t["eot_ms"] is None:
                    print(f"   MISSED {r['name']}: {t['text']!r}")
    return results, summarize(results, args.label or f"eot={args.eot} eager={args.eager} {' '.join(args.param)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set", help="directory with manifest.json (bench/make_turn_set.py)")
    ap.add_argument("--url", default="ws://localhost:8000")
    ap.add_argument("--key", default=os.environ.get("OPENFLUX_API_KEY"))
    ap.add_argument("--eot", type=float, default=0.7)
    ap.add_argument("--eager", type=float, default=None)
    ap.add_argument("--param", action="append", default=[], help="extra query parameter k=v")
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--label", default="")
    ap.add_argument("--verbose", "-v", action="store_true")
    ap.add_argument("--json")
    args = ap.parse_args()
    if args.key:
        HEADERS["Authorization"] = f"Token {args.key}"
    results, summary = asyncio.run(main_async(args))
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"summary": summary, "results": results}, f, indent=1)


if __name__ == "__main__":
    main()
