"""One audio stream through both models: shared features -> Nemotron (text) + EOU model (turns).

    engine = Engine(loaded_models)
    s = engine.new_stream()
    for pcm in packets: ticks = s.feed(pcm)   # float32 mono 16 kHz, any packet size
    ticks = s.finish()

Each Tick covers one 160 ms model step: the new Nemotron tokens, the EOU model's
per-frame end-of-turn probability, and whether it emitted <EOU>/<EOB> (after which
its context is reset, as the model requires). Turn events are built on top (Phase 3).

The scheduler steps many streams at once with `engine.step_streams(streams)`: one batched
step per model for all of them (Phase 4). `Stream.step()` is the same for a single stream.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Union

import numpy as np

from openflux.engine.features import StreamingFeaturizer
from openflux.engine.model_runner import ModelRunner, ModelStreamState, StepOutput

_FEATURE_KEYS = ("sample_rate", "features", "n_fft", "window_size", "window_stride", "window", "normalize")


@dataclass
class Tick:
    asr: StepOutput
    eou: StepOutput
    eou_emitted: bool  # EOU model emitted <EOU> in this step
    eob_emitted: bool  # ... or <EOB> (end of backchannel, e.g. "uh-huh")

    @property
    def logp_eou(self) -> float:
        """Highest per-frame log-probability of <EOU> in this step (-inf if no frames)."""
        w = self.eou.watch_logprobs
        return float(w.max()) if w is not None and w.numel() else float("-inf")

    @property
    def p_eou(self) -> float:
        return math.exp(self.logp_eou)


class Engine:
    def __init__(self, models, precision: str = "fp32", cuda_graphs: bool = False, max_batch: int = 64):
        asr_cfg, eou_cfg = models.asr.cfg.preprocessor, models.eou.cfg.preprocessor
        diff = [k for k in _FEATURE_KEYS if str(asr_cfg.get(k)) != str(eou_cfg.get(k))]
        if diff:
            raise ValueError(f"ASR and EOU models need identical features to share them; differ in {diff}")
        self.models = models
        self.featurizer = StreamingFeaturizer(models.asr.preprocessor, asr_cfg, models.device)
        self.precision = precision
        self.asr = ModelRunner(models.asr, precision=precision, cuda_graphs=cuda_graphs, max_batch=max_batch)
        self.eou = ModelRunner(models.eou, watch_token="<EOU>", precision=precision, cuda_graphs=cuda_graphs,
                               max_batch=max_batch)
        if self.asr.shape != self.eou.shape:
            raise ValueError(f"step shapes differ: asr={self.asr.shape} eou={self.eou.shape}; "
                             "run Nemotron with att_context [70,1]")
        vocab = models.eou.tokenizer.vocab
        self.eou_id = vocab.index("<EOU>")
        self.eob_id = vocab.index("<EOB>") if "<EOB>" in vocab else None
        self.asr_tokenizer = models.asr.tokenizer
        self.sample_rate = self.featurizer.sample_rate
        self.frame_seconds = models.asr_info.window_stride_s * models.asr_info.subsampling_factor
        # Audio per steady-state model step (160 ms): a stream needs one step per this much audio.
        self.step_seconds = self.asr.shape.shift * models.asr_info.window_stride_s
        # Vocabulary facts for the TurnManager (openflux.turn.Vocab).
        pieces = list(models.asr.tokenizer.vocab)
        self._word_start = [p.startswith("▁") for p in pieces]
        # Sentence punctuation only (Nemotron: , . ? ! : .. ...). Apostrophes/dashes/$% belong to words.
        self._punct = [bool(p.lstrip("▁")) and all(c in ".,?!:;" for c in p.lstrip("▁")) for p in pieces]

    @property
    def cuda_graphs(self) -> bool:
        """True while the encoders run as CUDA graphs (off if disabled or a capture failed)."""
        return self.asr.graph_buckets is not None and self.eou.graph_buckets is not None

    def warm_up(self, up_to: int) -> None:
        """One-time GPU setup for batches of up to `up_to` streams (decoder graphs, and the encoder
        CUDA graphs if enabled). Call before serving: otherwise the first time a batch grows,
        that round stalls for about a second."""
        self.asr.warm_up(up_to)
        self.eou.warm_up(up_to)

    def new_stream(self) -> "Stream":
        return Stream(self)

    def ingest_streams(self, streams: list["Stream"], pcms: list[np.ndarray]) -> None:
        """`Stream.ingest` for many streams: one batched feature call for all of them."""
        frames = self.featurizer.push_many([(s.feat, p) for s, p in zip(streams, pcms)])
        for s, f in zip(streams, frames):
            s._add(f)

    def step_streams(self, streams: list["Stream"]) -> list[Union[Tick, Exception]]:
        """One step for every stream (each must be ready()), batched per model. A stream whose
        input is closed and has less than a full chunk left gets a short final step.

        Returns a Tick per stream, or an Exception for a stream whose own output was bad (only
        that stream must be dropped). Raises if the shared GPU work failed: then every stream
        in the batch is unusable."""
        finals = [not s.full_ready() for s in streams]
        asr_out = self.asr.step([s.asr for s in streams], finals)
        eou_out = self.eou.step([s.eou for s in streams], finals)
        ticks: list[Union[Tick, Exception]] = []
        for s, a, u in zip(streams, asr_out, eou_out):
            if isinstance(a, Exception) or isinstance(u, Exception):
                ticks.append(a if isinstance(a, Exception) else u)
                continue
            eou = self.eou_id in u.tokens
            eob = self.eob_id is not None and self.eob_id in u.tokens
            if eou or eob:
                self.eou.reset_decoder(s.eou)
            ticks.append(Tick(asr=a, eou=u, eou_emitted=eou, eob_emitted=eob))
        return ticks

    def detokenize(self, ids: list[int]) -> str:
        return self.asr_tokenizer.ids_to_text(ids) if ids else ""

    def is_word_start(self, token_id: int) -> bool:
        return self._word_start[token_id]

    def is_punct(self, token_id: int) -> bool:
        return self._punct[token_id]


class Stream:
    def __init__(self, engine: Engine):
        self.e = engine
        self.feat = engine.featurizer.new_state()
        self.asr: ModelStreamState = engine.asr.new_state()
        self.eou: ModelStreamState = engine.eou.new_state()
        self.input_closed = False

    # ---- scheduler API: take in audio, then run one step at a time ---------------------------
    def ingest(self, pcm: np.ndarray) -> None:
        """Add float32 mono samples; computes features only (cheap), no model step."""
        self._add(self.e.featurizer.push(self.feat, pcm))

    def close_input(self) -> None:
        """No more audio: the tail becomes a (possibly short) last step."""
        if not self.input_closed:
            self._add(self.e.featurizer.finish(self.feat))
            self.input_closed = True

    def full_ready(self) -> bool:
        """A full-size step can run (both models step in lockstep, so their pending frames match)."""
        return self.e.asr.ready(self.asr) and self.e.eou.ready(self.eou)

    def ready(self) -> bool:
        """A model step can run now: a full chunk, or the short tail after close_input()."""
        return self.full_ready() or (self.input_closed and self.asr.pending.shape[1] > 0)

    def step(self) -> Tick:
        (tick,) = self.e.step_streams([self])
        if isinstance(tick, Exception):
            raise tick
        return tick

    @property
    def done(self) -> bool:
        return self.input_closed and self.asr.pending.shape[1] == 0

    @property
    def backlog_seconds(self) -> float:
        """Audio received but not yet run through the models."""
        return self.asr.pending.shape[1] * self.e.featurizer.hop / self.e.sample_rate

    # ---- convenience for tools/tests: run everything that is ready ---------------------------
    def feed(self, pcm: np.ndarray) -> list[Tick]:
        self.ingest(pcm)
        return self._drain()

    def finish(self) -> list[Tick]:
        self.close_input()
        return self._drain()

    def _drain(self) -> list[Tick]:
        ticks = []
        while self.ready():
            ticks.append(self.step())
        return ticks

    def _add(self, frames) -> None:
        self.e.asr.add_frames(self.asr, frames)
        self.e.eou.add_frames(self.eou, frames)
