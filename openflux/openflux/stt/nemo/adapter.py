"""NeMo cache-aware streaming RNNT models as a `StreamingSTT` (the reference adapter).

Covers Nemotron Speech Streaming and other NeMo cache-aware conformer RNNT models
(e.g. parakeet_realtime_eou_120m-v1) with settings only:
  * features: `StreamingFeaturizer` (exactly NeMo's offline features), batched per round
  * model steps: `ModelRunner` (batched encoder + label-looping RNNT decode, CUDA graphs)
  * a model with an <EOU>/<EOB> token reports it as `SttUpdate.eou`; the marker is removed
    from the text, and the decoder context is reset afterwards (that model family stops
    emitting otherwise, Phase 1)
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from openflux.stt.base import Piece, Result, SttInfo, SttUpdate
from openflux.stt.nemo.features import StreamingFeaturizer
from openflux.stt.nemo.models import load
from openflux.stt.nemo.runner import ModelRunner, ModelStreamState

_PUNCT = set(".,?!:;")


@dataclass
class NemoState:
    feat: object  # FeatureState
    run: ModelStreamState
    input_closed: bool = False
    extra: dict = field(default_factory=dict)


class NemoStreamingSTT:
    def __init__(self, model, info, device: str, precision: str = "fp32", cuda_graphs: bool = False,
                 max_batch: int = 64, name: Optional[str] = None):
        self.model = model
        self.model_info = info
        self.device = device
        self.featurizer = StreamingFeaturizer(model.preprocessor, model.cfg.preprocessor, device)
        self.runner = ModelRunner(model, precision=precision, cuda_graphs=cuda_graphs, max_batch=max_batch)
        self.frame_seconds = info.window_stride_s * info.subsampling_factor
        vocab = list(model.tokenizer.vocab)
        self._text = [p.replace("▁", "") for p in vocab]
        self._word_start = [p.startswith("▁") for p in vocab]
        self._punct = [bool(t) and all(c in _PUNCT for c in t) for t in self._text]
        # The model's own end-of-utterance markers (<EOU> end of turn, <EOB> end of backchannel).
        self._eou_ids = {vocab.index(t) for t in ("<EOU>", "<EOB>") if t in vocab}
        self._special = {i for i, p in enumerate(vocab) if p.startswith("<") and p.endswith(">")}
        self.info = SttInfo(
            backend="nemo", model=name or info.name, sample_rate=self.featurizer.sample_rate,
            step_seconds=self.runner.shape.shift * info.window_stride_s, has_eou=bool(self._eou_ids),
            punctuation=any(self._punct), details={})

    # ---- construction -----------------------------------------------------------------------
    @classmethod
    def from_settings(cls, s) -> "NemoStreamingSTT":
        model, info, device = load(s.asr_model, s.device, list(s.asr_att_context))
        return cls(model, info, device, precision=s.precision, cuda_graphs=s.cuda_graphs,
                   max_batch=s.max_batch, name=s.asr_model)

    # ---- StreamingSTT --------------------------------------------------------------------------
    def new_state(self) -> NemoState:
        return NemoState(feat=self.featurizer.new_state(), run=self.runner.new_state())

    def ingest(self, states: Sequence[NemoState], pcms: Sequence[np.ndarray]) -> None:
        frames = self.featurizer.push_many([(s.feat, p) for s, p in zip(states, pcms)])
        for s, f in zip(states, frames):
            self.runner.add_frames(s.run, f)

    def close_input(self, state: NemoState) -> None:
        if not state.input_closed:
            self.runner.add_frames(state.run, self.featurizer.finish(state.feat))
            state.input_closed = True

    def ready(self, state: NemoState) -> bool:
        return self.runner.ready(state.run) or (state.input_closed and state.run.pending.shape[1] > 0)

    def done(self, state: NemoState) -> bool:
        return state.input_closed and state.run.pending.shape[1] == 0

    def backlog_seconds(self, state: NemoState) -> float:
        return state.run.pending.shape[1] * self.featurizer.hop / self.featurizer.sample_rate

    def step(self, states: Sequence[NemoState]) -> list[Result]:
        finals = [not self.runner.ready(s.run) for s in states]
        outs = self.runner.step([s.run for s in states], finals)
        results: list[Result] = []
        for s, o in zip(states, outs):
            if isinstance(o, Exception):
                results.append(o)
                continue
            up = self._update(o)
            if up.eou:
                self.runner.reset_decoder(s.run)
            results.append(up)
        return results

    def _update(self, o) -> SttUpdate:
        fs = self.frame_seconds
        eou = any(t in self._eou_ids for t in o.tokens)
        pieces = [Piece(text=self._text[t], word_start=self._word_start[t], punct=self._punct[t],
                        time=round(f * fs, 3), prob=float(p))
                  for t, p, f in zip(o.tokens, o.token_probs, o.token_frames) if t not in self._special]
        return SttUpdate(start=o.frame_start * fs, end=(o.frame_start + o.n_frames) * fs, pieces=pieces, eou=eou)

    def finalize(self, states: Sequence[NemoState]) -> list[Result]:
        """Flush like the end of input (the encoder emits its held-back outputs and the decoder its
        pending words), then start the model afresh at the same audio position for the next turn.
        The live featurizer keeps going; the flush uses its held-back last frames from a copy."""
        results: list[Result] = []
        for s in states:
            try:
                run = s.run
                start = run.frames_out * self.frame_seconds
                if not s.input_closed:
                    tail = self.featurizer.finish(dataclasses.replace(s.feat))  # copy: the live state goes on
                    self.runner.add_frames(run, tail)
                pieces, eou = [], False
                while run.pending.shape[1] > 0:
                    (o,) = self.runner.step([run], True)
                    if isinstance(o, Exception):
                        raise o
                    up = self._update(o)
                    pieces += up.pieces
                    eou |= up.eou
                end = max(start, run.frames_out * self.frame_seconds)
                # Start afresh where the live featurizer continues (its next frame), same time base.
                self.runner.reset_decoder(run)
                run.pre_cache, run.step = None, 0
                run.frames_out = s.feat.next_frame // self.model_info.subsampling_factor
                results.append(SttUpdate(start=start, end=end, pieces=pieces, eou=eou, final=True))
            except Exception as e:  # noqa: BLE001 - this stream only
                results.append(e)
        return results

    def warm_up(self, max_batch: int) -> None:
        self.runner.warm_up(max_batch)

    def describe(self) -> dict:
        return {**self.model_info.as_dict(), "cuda_graphs": self.cuda_graphs}

    @property
    def cuda_graphs(self) -> bool:
        return self.runner.graph_buckets is not None
