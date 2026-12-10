"""Smart Turn's verdicts on every pause of a labelled set (bench/make_turn_set.py), offline, CPU only.

    python bench/smart_turn_pauses.py bench/turnset [--json out.json]

Mirrors the engine: Silero VAD finds the pauses; Smart Turn judges the turn's audio (from 0.5 s before
its first speech, at most 8 s) after 0.2 s, 0.6 s and 1.0 s of each pause. Each pause is labelled from
the set: "hesitation" (mid-sentence, the turn must go on) or "end" (the turn's speech ended). Prints
how P(complete) separates the two, the data behind the end-of-turn confidence and thresholds.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from openflux.config import Settings  # noqa: E402
from openflux.engine.smart_turn import SmartTurn  # noqa: E402
from openflux.engine.vad import SileroVAD  # noqa: E402

LAGS = (0.2, 0.6, 1.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set")
    ap.add_argument("--json")
    args = ap.parse_args()
    with open(os.path.join(args.set, "manifest.json")) as f:
        convs = json.load(f)
    st, vad = SmartTurn(Settings().smart_turn_model), SileroVAD()
    rows = []
    for c in convs:
        audio, sr = sf.read(os.path.join(args.set, c["wav"]), dtype="float32")
        vs = vad.new_state()
        vad.process([vs], [audio])
        ch = list(vs.changes)
        for k, (t, speaking) in enumerate(ch):
            if speaking:
                continue
            end = ch[k + 1][0] if k + 1 < len(ch) else len(audio) / sr
            turn = next((tr for tr in c["turns"] if tr["start"] - 0.3 <= t <= tr["end"] + 0.3), None)
            if turn is None or end - t < 0.2:
                continue
            if abs(t - turn["end"]) <= 0.3:
                kind = "end"
            elif any(a - 0.3 <= t <= b for a, b in turn["pauses"]):
                kind = "hesitation"
            else:
                kind = "other"  # a short pause inside speech (comma, stop consonant)
            start = max(int((turn["start"] - 0.5) * sr), 0)
            ps = {}
            for lag in LAGS:
                if end - t >= lag - 1e-6:
                    e = int((t + lag) * sr)
                    ps[lag] = round(st.predict(audio[max(start, e - 8 * sr): e]), 3)
            text = turn["text"]
            rows.append({"conv": c["name"], "kind": kind, "pause_s": round(end - t, 2), "p": ps, "turn": text,
                         "at": round(t - turn["start"], 2)})
    for kind in ("end", "hesitation", "other"):
        sel = [r for r in rows if r["kind"] == kind]
        print(f"\n{kind}: {len(sel)} pauses")
        for lag in LAGS:
            v = np.array([r["p"][lag] for r in sel if lag in r["p"]])
            if v.size:
                print(f"  after {lag:.1f} s ({v.size}): P p10 {np.percentile(v, 10):.2f}  p25 {np.percentile(v, 25):.2f}"
                      f"  p50 {np.percentile(v, 50):.2f}  p75 {np.percentile(v, 75):.2f}  p90 {np.percentile(v, 90):.2f}"
                      f"   >=0.5: {np.mean(v >= 0.5):.0%}  >=0.7: {np.mean(v >= 0.7):.0%}  >=0.9: {np.mean(v >= 0.9):.0%}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f, indent=1, default=str)


if __name__ == "__main__":
    main()
