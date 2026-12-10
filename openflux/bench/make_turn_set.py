"""Make a labelled turn-taking test set with Kokoro TTS: conversations whose user turns contain
mid-sentence hesitations (the turn must NOT end there) and end with silence (it must end there).

Run with a Python that has kokoro-onnx and faster-whisper (e.g. a Pipecat project with the
kokoro and whisper extras; the Kokoro model files are taken from Pipecat's cache):

    <venv>/python bench/make_turn_set.py --out bench/turnset [--voices af_heart,am_michael,...]

Each turn is synthesized as one whole sentence, so the speech before a hesitation keeps its
mid-sentence intonation (a sentence fragment synthesized alone ends with a falling, "finished"
tone, which would test the wrong thing). The cut goes at a word boundary: Whisper word timings,
then the quietest 10 ms within it. Writes <out>/<name>.wav (16 kHz) and <out>/manifest.json:

    {"name", "wav", "voice", "turns": [{"text", "start", "end", "pauses": [[start, end], ...]}]}

where `start`/`end` are the turn's speech (s) and `pauses` its hesitations.
"""

from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np
import soundfile as sf

SR = 16000

# "|" marks a hesitation: the sentence is clearly unfinished there.
TURNS = [
    "Hi, I need to book a flight.",
    "I want to travel from | Chennai to Hyderabad next Friday.",
    "Can you check if there is a | morning flight?",
    "Yes, that works for me.",
    "My booking reference is | alpha bravo four seven nine two.",
    "I was thinking about | maybe the evening one instead.",
    "What is the weather like in Bangalore today?",
    "Could you send the receipt to | my email address?",
    "No, I don't need a return ticket.",
    "I would like to change my seat to | an aisle seat near the front.",
    "How much does it cost?",
    "I need to cancel my appointment for | tomorrow at three.",
    "Okay.",
    "Please book a table for four people | at seven thirty tonight.",
    "The problem is that | the app keeps crashing when I log in.",
    "Can I pay with | a credit card?",
    "Thank you, that's all I needed.",
    "I live at | forty two Gandhi Road, | near the bus station.",
    "When does the store open on Sunday?",
    "I ordered a laptop last week and | it still hasn't arrived.",
    "Is it possible to | upgrade my plan without | losing my data?",
    "Sure, go ahead.",
    "My name is | Priya Sharma.",
    "Could you repeat that please?",
    "I'd like to speak with | someone from the billing department.",
    "What time is | the last train to Mumbai?",
    "That sounds good, let's do it.",
    "I'm calling because | I was charged twice for the same order.",
    "Do you have any rooms available for | the weekend of the twelfth?",
    "Great, thanks for your help.",
]
VOICES = "af_heart,am_michael,bf_emma,bm_george,hf_alpha,am_adam"


def words_of(text: str) -> list[str]:
    return [w for w in text.replace("|", " ").split()]


def cut_points(model, audio: np.ndarray, text: str) -> list[float]:
    """Times (s) in `audio` of the word boundaries marked "|" in `text`."""
    def norm(w: str) -> str:
        return "".join(ch for ch in w.lower() if ch.isalnum() or ch == "'")

    segs, _ = model.transcribe(audio, language="en", word_timestamps=True, vad_filter=False)
    ws = [w for s in segs for w in s.words]
    heard = [norm(w.word) for w in ws]
    # Whisper may write "forty two" as "42", so find each mark by the word just before it (the
    # marks are never placed after a number), searching on from the previous mark.
    ends, at = [], 0
    for prefix in text.split("|")[:-1]:
        last = norm(prefix.split()[-1])
        try:
            at = heard.index(last, at) + 1
        except ValueError:
            raise ValueError(f"no {last!r} in Whisper's {' '.join(heard)!r} ({text!r})") from None
        if at >= len(ws):
            raise ValueError(f"nothing after {last!r} in {' '.join(heard)!r}")
        ends.append(at)
    hop = SR // 100
    db = 20 * np.log10(np.sqrt(np.convolve(audio ** 2, np.ones(hop) / hop, mode="same")) + 1e-9)
    out = []
    for k in ends:
        lo, hi = ws[k - 1].end - 0.08, ws[k].start + 0.08
        i0, i1 = int(max(lo, 0) * SR), int(min(hi, len(audio) / SR) * SR)
        out.append((i0 + int(np.argmin(db[i0:i1:hop])) * hop) / SR if i1 > i0 else (ws[k - 1].end + ws[k].start) / 2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="bench/turnset")
    ap.add_argument("--voices", default=VOICES)
    ap.add_argument("--turns-per-conversation", type=int, default=5)
    ap.add_argument("--pause", default="0.5,1.4", help="hesitation length range (s)")
    ap.add_argument("--gap", type=float, default=3.0, help="silence after each turn (the bot's reply)")
    ap.add_argument("--noise-db", type=float, default=-60.0, help="background noise level (dBFS)")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    import soxr
    from faster_whisper import WhisperModel
    from kokoro_onnx import Kokoro

    cache = os.path.expanduser("~/.cache/pipecat/kokoro-onnx")
    tts = Kokoro(os.path.join(cache, "kokoro-v1.0.onnx"), os.path.join(cache, "voices-v1.0.bin"))
    asr = WhisperModel("small", device="cpu", compute_type="int8")
    rng = random.Random(args.seed)
    p_lo, p_hi = map(float, args.pause.split(","))
    os.makedirs(args.out, exist_ok=True)

    manifest = []
    voices = args.voices.split(",")
    tpc = args.turns_per_conversation
    for vi, voice in enumerate(voices):
        order = TURNS[:]
        rng.shuffle(order)
        for ci in range(0, len(order), tpc):
            name = f"{voice}_{ci // tpc}"
            pieces, turns, t = [np.zeros(int(SR * 1.0), np.float32)], [], 1.0
            for text in order[ci: ci + tpc]:
                a, sr = tts.create(text.replace("|", ""), voice=voice, speed=1.0, lang="en-us")
                a = soxr.resample(np.asarray(a, np.float32), sr, SR)
                nz = np.nonzero(np.abs(a) > 1e-3)[0]
                a = a[max(nz[0] - SR // 50, 0): nz[-1] + SR // 50]  # trim Kokoro's own silence
                cuts = cut_points(asr, a, text) if "|" in text else []
                turn = {"text": text.replace(" |", ""), "start": round(t, 3), "pauses": []}
                prev = 0
                for c in cuts + [len(a) / SR]:
                    seg = a[int(prev * SR): int(c * SR)]
                    pieces.append(seg)
                    t += len(seg) / SR
                    if c < len(a) / SR:
                        p = rng.uniform(p_lo, p_hi)
                        turn["pauses"].append([round(t, 3), round(t + p, 3)])
                        pieces.append(np.zeros(int(SR * p), np.float32))
                        t += p
                    prev = c
                turn["end"] = round(t, 3)
                turns.append(turn)
                pieces.append(np.zeros(int(SR * args.gap), np.float32))
                t += args.gap
            audio = np.concatenate(pieces)
            audio += np.random.default_rng(args.seed + len(manifest)).normal(
                0, 10 ** (args.noise_db / 20), audio.size).astype(np.float32)
            path = os.path.join(args.out, name + ".wav")
            sf.write(path, np.clip(audio, -1, 1), SR, subtype="PCM_16")
            manifest.append({"name": name, "wav": os.path.basename(path), "voice": voice, "turns": turns})
            print(f"{name}: {len(audio) / SR:.1f} s, {len(turns)} turns, "
                  f"{sum(len(x['pauses']) for x in turns)} hesitations")
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    n_t = sum(len(m["turns"]) for m in manifest)
    n_p = sum(len(x["pauses"]) for m in manifest for x in m["turns"])
    print(f"{len(manifest)} conversations, {n_t} turns, {n_p} hesitations -> {args.out}")


if __name__ == "__main__":
    main()
