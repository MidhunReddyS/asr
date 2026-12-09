"""Phase 4: batched engine steps, measured directly on the GPU (no WebSockets).

    python bench/batch_bench.py --check 16                 # batched output == one-stream-at-a-time output?
    python bench/batch_bench.py --sweep 1,4,8,16,32        # batched step time per batch size
    python bench/batch_bench.py --sweep 1,32 --precision bf16

--check runs N LibriSpeech clips (plus the turn test clips) one at a time (fp32), then
all together (batched features and model steps, at --precision) with staggered starts
(so streams are at different steps and decoder resets happen at different times inside
a batch), and compares the tokens per stream.

--sweep times one round of the scheduler for B live streams: ingest 160 ms of audio
into each (one batched feature call), then one batched STT step. A stream
needs one step per 160 ms of audio, so B streams keep up while the round takes < 160 ms.

Safety: a 2026-12-09 sweep up to 128 streams crashed the dev laptop (WHEA fatal hardware
error + HYPERVISOR_ERROR bugcheck, under WSL2 GPU passthrough). So the sweep caps this
process's GPU memory (--gpu-mem-fraction), stops on CUDA OOM, stops at the first batch size
whose round p95 is over --stop-ms, and idles between sizes. Stop other GPU work first.
"""

from __future__ import annotations

import argparse
import dataclasses
import io
import os
import statistics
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
from openflux.engine.stream import Engine  # noqa: E402
from openflux.stt.base import pieces_text  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "..", "tests", "data")
STEP = 2560  # 160 ms at 16 kHz


def load_clips(limit: int) -> list[tuple[str, np.ndarray]]:
    clips = []
    for name in ("two_turns.wav", "three_turns.wav"):
        audio, sr = sf.read(os.path.join(DATA, name), dtype="float32")
        assert sr == 16000, (name, sr)
        clips.append((name, audio))
    path = hf_hub_download("hf-internal-testing/librispeech_asr_dummy",
                           "clean/validation-00000-of-00001.parquet", repo_type="dataset")
    for r in pq.read_table(path).to_pylist()[:max(0, limit - len(clips))]:
        audio, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        clips.append((r["id"], audio))
    return clips


def make_engine(stt_like, s, precision: str, cuda_graphs: bool, max_batch: int) -> Engine:
    """A NeMo STT adapter (sharing `stt_like`'s loaded model) + Silero VAD, as the server runs it
    (Smart Turn left out: it runs once per pause in a worker thread, not per round)."""
    from openflux.engine.vad import SileroVAD
    from openflux.stt.nemo.adapter import NemoStreamingSTT

    stt = NemoStreamingSTT(stt_like.model, stt_like.model_info, stt_like.device, precision=precision,
                           cuda_graphs=cuda_graphs, max_batch=max_batch, name=s.asr_model)
    e = Engine(stt, vad=SileroVAD())
    e.precision = precision
    return e


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# ---- --check ---------------------------------------------------------------------------------------
def solo(engine: Engine, audio: np.ndarray) -> tuple[list, int]:
    s = engine.new_stream()
    toks, eous = [], 0
    for i in range(0, len(audio), STEP):
        for t in s.feed(audio[i: i + STEP]):
            toks += t.stt.pieces
            eous += t.stt.eou
    for t in s.finish():
        toks += t.stt.pieces
        eous += t.stt.eou
    return toks, eous


def batched(engine: Engine, clips: list[np.ndarray], stagger: int) -> tuple[list[list[int]], list[int], list[int]]:
    """All clips at once; clip i starts `i*stagger` rounds late. Returns tokens, EOU counts, batch sizes."""
    n = len(clips)
    streams = [engine.new_stream() for _ in clips]
    pos = [0] * n
    toks: list[list[int]] = [[] for _ in clips]
    eous = [0] * n
    sizes = []
    rnd = 0
    while not all(s.done for s in streams):
        todo = []  # this round's audio goes in through one batched feature call, as in the scheduler
        for i, (s, a) in enumerate(zip(streams, clips)):
            if rnd < i * stagger or s.input_closed:
                continue
            if pos[i] < len(a):
                todo.append((s, a[pos[i]: pos[i] + STEP]))
                pos[i] += STEP
            else:
                s.close_input()
        if todo:
            engine.ingest_streams([s for s, _ in todo], [a for _, a in todo])
        ready = [i for i, s in enumerate(streams) if s.ready()]
        if ready:
            sizes.append(len(ready))
            for i, t in zip(ready, engine.step_streams([streams[i] for i in ready])):
                toks[i] += t.stt.pieces
                eous[i] += t.stt.eou
        rnd += 1
    return toks, eous, sizes


def check(engine: Engine, ref_engine: Engine, n: int, stagger: int) -> bool:
    clips = load_clips(n)
    print(f"--check: {len(clips)} clips, {sum(len(a) for _, a in clips) / 16000:.0f}s of audio, "
          f"stagger {stagger} rounds, precision {engine.precision}, CUDA graphs {engine.cuda_graphs} "
          f"(reference: one stream at a time, "
          f"{ref_engine.precision})")
    ref = [solo(ref_engine, a) for _, a in clips]
    got_toks, got_eous, sizes = batched(engine, [a for _, a in clips], stagger)
    same = 0
    key = lambda ps: [p.text for p in ps]  # noqa: E731
    shifted = 0  # pieces whose time moved by a frame (fp32 batched-vs-solo noise; text unaffected)
    for (name, _), (rt, re_), gt, ge in zip(clips, ref, got_toks, got_eous):
        ok = key(rt) == key(gt) and re_ == ge
        shifted += sum(a.time != b.time for a, b in zip(rt, gt))
        same += ok
        if not ok:
            print(f"  DIFF {name}: eou {re_} vs {ge}\n    solo   : {pieces_text(rt)}\n"
                  f"    batched: {pieces_text(gt)}")
    wer = jiwer.wer([pieces_text(t) or "-" for t, _ in ref], [pieces_text(t) or "-" for t in got_toks])
    print(f"  batch sizes: max {max(sizes)}, mean {statistics.mean(sizes):.1f}")
    print(f"  identical text and EOUs: {same}/{len(clips)}; WER batched vs solo {wer * 100:.2f}%; "
          f"word times shifted by a frame: {shifted}")
    return same == len(clips)


# ---- --sweep ---------------------------------------------------------------------------------------
def sweep(engine: Engine, sizes: list[int], rounds: int, stop_ms: float, pause: float) -> None:
    speech = np.concatenate([a for _, a in load_clips(8)])
    print(f"--sweep: precision {engine.precision}, CUDA graphs {engine.cuda_graphs}, {rounds} timed rounds per batch size "
          f"(a stream keeps up while a round < 160 ms)")
    print(f"{'streams':>8} {'ingest ms':>10} {'step p50':>9} {'step p95':>9} {'round p95':>10} "
          f"{'ms/stream':>10} {'x realtime':>11} {'GPU MB':>8}")
    for i, b in enumerate(sorted(sizes)):
        if i:
            time.sleep(pause)  # let the GPU idle between sizes
        try:
            r95 = _sweep_one(engine, speech, b, rounds)
        except torch.cuda.OutOfMemoryError:
            print(f"{b:>8}  CUDA out of memory (under the --gpu-mem-fraction cap); stopping")
            return
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if r95 > stop_ms:
            print(f"round p95 {r95:.0f} ms > --stop-ms {stop_ms:.0f}; not trying bigger batches")
            return


def _sweep_one(engine: Engine, speech: np.ndarray, b: int, rounds: int) -> float:
    """Time `rounds` scheduler rounds for b streams; print a table row; return round p95 (ms)."""
    streams = [engine.new_stream() for _ in range(b)]
    offs = [(i * 7919 * STEP) % (len(speech) - STEP * (rounds + 20)) for i in range(b)]  # different audio
    ingest_t, step_t = [], []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for r in range(rounds + 5):
        sync()
        t0 = time.perf_counter()
        engine.ingest_streams(streams, [speech[o + r * STEP: o + (r + 1) * STEP] for o in offs])
        sync()
        t1 = time.perf_counter()
        engine.step_streams([s for s in streams if s.ready()])
        sync()
        t2 = time.perf_counter()
        if r >= 5:  # skip the first steps (shape changes, allocator warm-up)
            ingest_t.append((t1 - t0) * 1000)
            step_t.append((t2 - t1) * 1000)
    rounds_t = [a + b_ for a, b_ in zip(ingest_t, step_t)]
    p = lambda xs, q: float(np.percentile(xs, q))  # noqa: E731
    mem = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0
    print(f"{b:>8} {p(ingest_t, 50):>10.1f} {p(step_t, 50):>9.1f} {p(step_t, 95):>9.1f} "
          f"{p(rounds_t, 95):>10.1f} {p(rounds_t, 50) / b:>10.2f} {160 * b / p(rounds_t, 50):>11.1f} "
          f"{mem:>8.0f}", flush=True)
    return p(rounds_t, 95)


def main() -> None:
    s = Settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", type=int, default=0, metavar="N", help="parity check on N clips")
    ap.add_argument("--stagger", type=int, default=3, help="--check: rounds between stream starts")
    ap.add_argument("--sweep", default="", help="comma-separated batch sizes")
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--stop-ms", type=float, default=320, help="--sweep: stop once a round's p95 exceeds this")
    ap.add_argument("--pause", type=float, default=3.0, help="--sweep: seconds to idle between batch sizes")
    ap.add_argument("--gpu-mem-fraction", type=float, default=0.6,
                    help="cap this process's GPU memory: fail with OOM instead of spilling into shared memory")
    ap.add_argument("--precision", default=s.precision, choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--device", default=s.device)
    ap.add_argument("--cuda-graphs", type=int, default=int(s.cuda_graphs), choices=[0, 1],
                    help="run the encoders as CUDA graphs (the --check reference never does)")
    args = ap.parse_args()

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)
    from openflux.stt import load_stt

    s = dataclasses.replace(s, device=args.device)
    base = load_stt(s)
    sizes = [int(x) for x in args.sweep.split(",")] if args.sweep else []
    engine = make_engine(base, s, args.precision, bool(args.cuda_graphs), max(sizes + [args.check, 1]))
    engine.warm_up(max(sizes + [args.check, 1]))  # as the server does at start
    ok = True
    if args.check:
        ok = check(engine, make_engine(base, s, "fp32", False, 1), args.check, args.stagger)
    if args.sweep:
        sweep(engine, sizes, args.rounds, args.stop_ms, args.pause)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
