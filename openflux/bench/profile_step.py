"""Where does a batched engine step spend its time? (Phase 4)

    python bench/profile_step.py --streams 8 --rounds 15

Runs B streams of speech for a few warm-up rounds, then profiles `rounds` scheduler
rounds with cProfile (Python time, including waits on the GPU) and prints the top
functions by cumulative and by own time. Light load: one small batch, a few seconds.
"""

from __future__ import annotations

import argparse
import cProfile
import os
import pstats
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from bench.batch_bench import STEP, load_clips, sync  # noqa: E402
from openflux.config import Settings  # noqa: E402
from openflux.engine.models import load_all  # noqa: E402
from openflux.engine.stream import Engine  # noqa: E402


def split(engine, run, args) -> None:
    """Synced wall time per stage: wraps the encoder, the RNNT decoding, and our _collect."""
    import time
    from collections import defaultdict

    totals: dict[str, float] = defaultdict(float)

    def timed(name, fn):
        def wrapper(*a, **k):
            sync()
            t0 = time.perf_counter()
            out = fn(*a, **k)
            sync()
            totals[name] += time.perf_counter() - t0
            return out
        return wrapper

    for role, runner in (("asr", engine.asr), ("eou", engine.eou)):
        m = runner.model
        m.encoder.cache_aware_stream_step = timed(f"{role} encoder", m.encoder.cache_aware_stream_step)
        for impl in ("cuda_graphs_impl", "torch_impl"):
            setattr(runner.decoder, impl, timed(f"{role} rnnt decode", getattr(runner.decoder, impl)))
        runner._collect = timed(f"{role} _collect", runner._collect)
    from openflux.engine import model_runner
    model_runner._EncoderGraph.run = timed("encoder graphs", model_runner._EncoderGraph.run)  # both models
    engine.featurizer.push_many = timed("features", engine.featurizer.push_many)
    sync()
    t0 = time.perf_counter()
    run(5, args.rounds)
    wall = time.perf_counter() - t0
    print(f"\n{args.streams} streams, {args.rounds} rounds: {1000 * wall / args.rounds:.1f} ms per round (synced)")
    for name, t in sorted(totals.items(), key=lambda kv: -kv[1]):
        print(f"  {name:<18} {1000 * t / args.rounds:7.1f} ms/round")
    print(f"  {'other':<18} {1000 * (wall - sum(totals.values())) / args.rounds:7.1f} ms/round")


def main() -> None:
    s = Settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--precision", default=s.precision)
    ap.add_argument("--cuda-graphs", type=int, default=int(s.cuda_graphs), choices=[0, 1])
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--split", action="store_true", help="synced time per stage instead of cProfile")
    args = ap.parse_args()

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.5)
    engine = Engine(load_all(s.asr_model, s.eou_model, s.device, list(s.asr_att_context)), precision=args.precision,
                    cuda_graphs=bool(args.cuda_graphs), max_batch=max(1, args.streams))
    engine.warm_up(args.streams)
    speech = np.concatenate([a for _, a in load_clips(8)])
    streams = [engine.new_stream() for _ in range(args.streams)]
    offs = [i * 37 * STEP for i in range(args.streams)]

    def run(r0: int, n: int) -> None:
        for r in range(r0, r0 + n):
            engine.ingest_streams(streams, [speech[o + r * STEP: o + (r + 1) * STEP] for o in offs])
            engine.step_streams([st for st in streams if st.ready()])
        sync()

    run(0, 5)  # warm-up
    if args.split:
        split(engine, run, args)
        return
    prof = cProfile.Profile()
    prof.enable()
    run(5, args.rounds)
    prof.disable()
    st = pstats.Stats(prof)
    total = st.total_tt
    print(f"\n{args.streams} streams, {args.rounds} rounds: {1000 * total / args.rounds:.1f} ms per round\n")
    st.sort_stats("cumulative").print_stats(args.top)
    st.sort_stats("tottime").print_stats(args.top)


if __name__ == "__main__":
    main()
