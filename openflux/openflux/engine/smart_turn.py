"""Smart Turn v3 (pipecat-ai, BSD-2): P(the speaker has finished their turn) from audio (Phase 5).

Runs once per pause, on up to the last 8 s of the turn's audio (16 kHz mono), in a small
worker-thread pool so it never blocks the GPU scheduler. CPU int8 ONNX by default
(~30 ms inference + Whisper features per call on the dev laptop).

Input, per the model card: Whisper log-mel features of exactly 8 s, with the audio at the END
and zero padding at the start.
"""

from __future__ import annotations

import logging
import os
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable, Optional

import numpy as np

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
MAX_SECONDS = 8
DEFAULT_MODEL = "pipecat-ai/smart-turn-v3:smart-turn-v3.2-cpu.onnx"


def resolve_model(spec: str) -> str:
    """A local .onnx path, or "<hf repo>:<file>" (downloaded once into the HF cache)."""
    if os.path.exists(spec):
        return spec
    repo, _, filename = spec.partition(":")
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, filename)


class SmartTurn:
    def __init__(self, model: str = DEFAULT_MODEL, workers: int = 2, threads: int = 1):
        import onnxruntime as ort
        from transformers import WhisperFeatureExtractor

        opts = ort.SessionOptions()
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.path = resolve_model(model)
        self.session = ort.InferenceSession(self.path, opts, providers=["CPUExecutionProvider"])
        self.features = WhisperFeatureExtractor(chunk_length=MAX_SECONDS)
        self.workers = workers
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="smart-turn")
        self.recent: deque = deque(maxlen=500)  # (finished at, queue wait s, run s) per call
        self.predict(np.zeros(SAMPLE_RATE, dtype=np.float32))  # warm-up

    def predict(self, audio: np.ndarray) -> float:
        """P(turn complete) for float32 16 kHz mono audio (the end of the turn so far)."""
        n = MAX_SECONDS * SAMPLE_RATE
        a = audio[-n:].astype(np.float32, copy=False)
        if a.size < n:  # audio at the end, zeros at the start
            a = np.concatenate([np.zeros(n - a.size, dtype=np.float32), a])
        feats = self.features(a, sampling_rate=SAMPLE_RATE, return_tensors="np", padding="max_length",
                              max_length=n, truncation=True, do_normalize=True).input_features
        out = self.session.run(None, {"input_features": feats.astype(np.float32)})
        return float(np.asarray(out[0]).reshape(-1)[0])

    def _timed(self, audio: np.ndarray, submitted: float) -> float:
        t0 = time.perf_counter()
        p = self.predict(audio)
        t1 = time.perf_counter()
        self.recent.append((t1, t0 - submitted, t1 - t0))
        return p

    def stats(self, window: float = 30.0) -> dict:
        """Per-call queue wait and run time (ms) over the last `window` seconds."""
        now = time.perf_counter()
        xs = [r for r in list(self.recent) if now - r[0] <= window]
        pct = lambda v, q: round(1000 * sorted(v)[min(len(v) - 1, int(q * len(v)))], 1) if v else 0.0  # noqa: E731
        wait, run = [r[1] for r in xs], [r[2] for r in xs]
        return {"window_s": window, "calls": len(xs), "workers": self.workers,
                "p50_wait_ms": pct(wait, 0.5), "p95_wait_ms": pct(wait, 0.95),
                "p50_run_ms": pct(run, 0.5), "p95_run_ms": pct(run, 0.95)}

    def submit(self, audio: np.ndarray, done: Optional[Callable[[], None]] = None) -> Future:
        fut = self.pool.submit(self._timed, audio, time.perf_counter())
        if done is not None:
            fut.add_done_callback(lambda _: done())
        return fut

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)
