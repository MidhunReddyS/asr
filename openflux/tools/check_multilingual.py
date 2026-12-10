"""Check a multilingual model (e.g. nvidia/nemotron-3.5-asr-streaming-0.6b) end to end.

    OPENFLUX_ASR_MODEL=nvidia/nemotron-3.5-asr-streaming-0.6b OPENFLUX_ASR_ATT_CONTEXT=56,1 \
        python tools/check_multilingual.py hindi.wav:hi-IN telugu.wav:te-IN english.wav:en-US

For each clip it prints:
  * the model's languages (what language_hint accepts),
  * streaming text with the clip's language pinned and with "auto" (and the detected language),
  * NeMo's offline transcribe() with the same language,
and fails if streaming and offline differ (they should match word for word, as for the English
model: Phase 1). Clips: any WAV, any sample rate; "path:lang" or just "path" (auto only).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import unicodedata

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import soxr  # noqa: E402
import torch  # noqa: E402

from openflux.config import Settings  # noqa: E402
from openflux.engine.build import build_engine  # noqa: E402
from openflux.stt.base import pieces_text  # noqa: E402

_TAG = re.compile(r"<[^<>\s]+>")


def norm(text: str) -> str:
    """Lower case, no punctuation or language tags; keeps letters of every script."""
    text = _TAG.sub(" ", text).lower()
    text = "".join(c if (unicodedata.category(c)[0] in "LMN" or c == "'") else " " for c in text)
    return " ".join(text.split())


def stream(engine, audio: np.ndarray, language, packet: int):
    s = engine.new_stream(language=language)
    pieces, langs = [], []
    ticks = []
    for i in range(0, len(audio), packet):
        ticks += s.feed(audio[i: i + packet])
    ticks += s.finish()
    for t in ticks:
        pieces.extend(t.stt.pieces)
        if getattr(t.stt, "language", None):
            langs.append(t.stt.language)
    return pieces_text(pieces), langs


def offline(engine, audio: np.ndarray, language) -> str:
    kw = {"target_lang": language} if language else {}
    with torch.inference_mode():
        out = engine.stt.model.transcribe([audio], batch_size=1, verbose=False, **kw)[0]
    return _TAG.sub("", out.text if hasattr(out, "text") else out).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+", help="path.wav[:language]")
    ap.add_argument("--packet-ms", type=int, default=20)
    args = ap.parse_args()

    s = Settings()
    engine = build_engine(s, smart_turn=False)
    info = engine.stt.info
    print(f"model {info.model} ({type(engine.stt.model).__name__}), step {info.step_seconds * 1000:.0f} ms")
    if not info.languages:
        print("this is a single-language model: nothing to check")
        sys.exit(1)
    print(f"{len(info.languages)} languages (default {info.default_language}): {', '.join(info.languages)}\n")

    sr_model = engine.sample_rate
    packet = sr_model * args.packet_ms // 1000
    bad = 0
    for clip in args.clips:
        path, _, lang = clip.rpartition(":") if ":" in os.path.basename(clip) else (clip, "", "")
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        if sr != sr_model:
            audio = soxr.resample(audio, sr, sr_model).astype(np.float32)
        print(f"== {path} ({len(audio) / sr_model:.1f} s), language {lang or 'auto'}")
        for mode in ([lang] if lang else []) + ["auto"]:
            if mode not in info.languages and mode != "auto":
                print(f"  {mode}: not one of the model's languages")
                bad += 1
                continue
            st, seen = stream(engine, audio, mode, packet)
            off = offline(engine, audio, mode)
            same = norm(st) == norm(off)
            bad += not same
            print(f"  [{mode}] streaming: {st}")
            if seen:
                print(f"  [{mode}] detected : {', '.join(dict.fromkeys(seen))}")
            print(f"  [{mode}] offline  : {off}")
            print(f"  [{mode}] {'MATCH' if same else 'DIFFERENT'}")
        print()
    print("OK: streaming matches offline" if not bad else f"{bad} check(s) failed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
