"""Phase 1 exit test: streaming engine vs offline transcribe() on LibriSpeech clips.

    python tools/eval_parity.py [--limit 73] [--packet-ms 20]

Uses hf-internal-testing/librispeech_asr_dummy (73 validation-clean clips, ~9 MB).
Reports WER against the references for offline and streaming, and the WER between them.
"""

from __future__ import annotations

import argparse
import dataclasses
import io
import os
import re
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import jiwer  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402

from openflux.config import Settings  # noqa: E402
from openflux.engine.build import build_engine  # noqa: E402
from openflux.engine.stream import Engine  # noqa: E402
from openflux.stt.base import pieces_text  # noqa: E402


def norm(text: str) -> str:
    text = text.lower().replace("-", " ")
    text = re.sub(r"[^a-z' ]+", " ", text)
    return " ".join(text.split())


def load_clips(limit: int):
    path = hf_hub_download("hf-internal-testing/librispeech_asr_dummy",
                           "clean/validation-00000-of-00001.parquet", repo_type="dataset")
    rows = pq.read_table(path).to_pylist()[:limit]
    for r in rows:
        audio, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        yield r["id"], audio, sr, r["text"]


def stream_text(engine: Engine, audio: np.ndarray, packet: int) -> str:
    s = engine.new_stream()
    pieces = []
    for i in range(0, len(audio), packet):
        for t in s.feed(audio[i: i + packet]):
            pieces.extend(t.stt.pieces)
    for t in s.finish():
        pieces.extend(t.stt.pieces)
    return pieces_text(pieces)


def main() -> None:
    s = Settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=73)
    ap.add_argument("--packet-ms", type=int, default=20)
    ap.add_argument("--device", default=s.device)
    ap.add_argument("--show", type=int, default=5, help="print this many differing pairs")
    args = ap.parse_args()

    s = dataclasses.replace(s, device=args.device)
    engine = build_engine(s, smart_turn=False)  # text only (NeMo backend: compared with offline transcribe())

    refs, offs, strs = [], [], []
    audio_s = stream_s = 0.0
    for cid, audio, sr, ref in load_clips(args.limit):
        assert sr == engine.sample_rate, sr
        with torch.inference_mode():
            off = engine.stt.model.transcribe([audio], batch_size=1, verbose=False)[0]
        off = off.text if hasattr(off, "text") else off
        t0 = time.perf_counter()
        st = stream_text(engine, audio, sr * args.packet_ms // 1000)
        stream_s += time.perf_counter() - t0
        audio_s += len(audio) / sr
        refs.append(norm(ref)); offs.append(norm(off)); strs.append(norm(st))
        if offs[-1] != strs[-1] and args.show > 0:
            args.show -= 1
            print(f"DIFF {cid}\n  offline: {off}\n  stream : {st}")

    print(f"\nclips={len(refs)} audio={audio_s:.0f}s att_context={list(s.asr_att_context)}")
    print(f"WER offline   vs ref: {jiwer.wer(refs, offs) * 100:.2f}%")
    print(f"WER streaming vs ref: {jiwer.wer(refs, strs) * 100:.2f}%")
    print(f"WER streaming vs offline: {jiwer.wer(offs, strs) * 100:.2f}%  "
          f"identical={sum(a == b for a, b in zip(offs, strs))}/{len(refs)}")
    print(f"streaming speed: {audio_s / stream_s:.2f}x real time (STT + VAD, this GPU)")


if __name__ == "__main__":
    main()
