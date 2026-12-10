"""NeMo cache-aware streaming RNNT models as a `StreamingSTT` (the reference adapter).

Covers Nemotron Speech Streaming and other NeMo cache-aware conformer RNNT models
(e.g. parakeet_realtime_eou_120m-v1) with settings only:
  * features: `StreamingFeaturizer` (exactly NeMo's offline features), batched per round
  * model steps: `ModelRunner` (batched encoder + label-looping RNNT decode, CUDA graphs)
  * a model with an <EOU>/<EOB> token reports it as `SttUpdate.eou`; the marker is removed
    from the text, and the decoder context is reset afterwards (that model family stops
    emitting otherwise, Phase 1)
  * multilingual prompt models (Nemotron 3.5 ASR Streaming): each stream gets a language
    prompt ("hi-IN", "auto", ...); language tags the model writes (<hi-IN>) are removed from
    the text and reported as `SttUpdate.language`
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
import re
from typing import Optional, Sequence

import numpy as np

from openflux.stt.base import Piece, Result, SttInfo, SttUpdate, resolve_language
from openflux.stt.nemo.features import StreamingFeaturizer
from openflux.stt.nemo.models import boost_phrases_from, load
from openflux.stt.nemo.runner import ModelRunner, ModelStreamState

_PUNCT = set(".,?!:;")
_LANG_TAG = re.compile(r"^<([a-z]{2,3}(?:-[A-Za-z0-9]{2,4})*)>$")



@dataclass
class NemoState:
    feat: object  # FeatureState
    run: ModelStreamState
    input_closed: bool = False
    extra: dict = field(default_factory=dict)


class NemoStreamingSTT:
    def __init__(self, model, info, device: str, precision: str = "fp32", cuda_graphs: bool = False,
                 max_batch: int = 64, name: Optional[str] = None, default_language: Optional[str] = None):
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
        # Language tags (<hi-IN>) of a multilingual model: removed from the text like every <...>
        # token, and reported as the recognised language.
        self._lang_tags = {i: m.group(1) for i, p in enumerate(vocab) if (m := _LANG_TAG.match(p))}
        languages = list(self.runner.prompt_dict)
        default = None
        if languages:
            want = default_language or ("auto" if "auto" in self.runner.prompt_dict else languages[0])
            default = resolve_language(want, languages, None)
        self.info = SttInfo(
            backend="nemo", model=name or info.name, sample_rate=self.featurizer.sample_rate,
            step_seconds=self.runner.shape.shift * info.window_stride_s, has_eou=bool(self._eou_ids),
            punctuation=any(self._punct), languages=languages, default_language=default, details={})

    # ---- construction -----------------------------------------------------------------------
    @classmethod
    def from_settings(cls, s) -> "NemoStreamingSTT":
        phrases = boost_phrases_from(s.boost_phrases, s.boost_file)
        boost = dict(boost_phrases=phrases, boost_alpha=s.boost_alpha) if phrases else {}
        model, info, device = load(s.asr_model, s.device, list(s.asr_att_context), **boost)
        stt = cls(model, info, device, precision=s.precision, cuda_graphs=s.cuda_graphs,
                  max_batch=s.max_batch, name=s.asr_model, default_language=s.default_language or None)
        stt.boost = {"phrases": len(phrases), "alpha": s.boost_alpha} if phrases else None
        return stt

    # ---- StreamingSTT --------------------------------------------------------------------------
    def new_state(self, language: Optional[str] = None) -> NemoState:
        prompt = None
        if self.info.languages:
            lang = resolve_language(language, self.info.languages, self.info.default_language)
            prompt = self.runner.prompt_dict[lang]
        elif language is not None:
            raise ValueError(f"{self.info.model} is a single-language model; no language can be chosen")
        return NemoState(feat=self.featurizer.new_state(), run=self.runner.new_state(prompt))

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
        tags = [self._lang_tags[t] for t in o.tokens if t in self._lang_tags]
        return SttUpdate(start=o.frame_start * fs, end=(o.frame_start + o.n_frames) * fs, pieces=pieces, eou=eou,
                         language=tags[-1] if tags else None)

    def finalize(self, states: Sequence[NemoState],
                 until: Optional[Sequence[Optional[float]]] = None) -> list[Result]:
        """Flush like the end of input (the encoder emits its held-back outputs and the decoder its
        pending words) for the audio up to `until` (per stream; None = all received), then start
        the model afresh there for the next turn. Audio received after `until` is not part of
        this turn: it goes to the fresh model (with a short pause the next sentence may already
        have started). The live featurizer keeps going; the flush computes its held-back last
        frames from a copy. All streams are flushed together, batched."""
        fs = self.frame_seconds
        hop = self.featurizer.hop
        until = list(until) if until is not None else [None] * len(states)
        starts = [s.run.frames_out * fs for s in states]
        restart_at: list[int] = []  # feature frame where each fresh model starts
        keeps: list = []  # frames after the cut, already computed: they go to the fresh model
        need_tail: list = []
        for s, u in zip(states, until):
            run, nf = s.run, s.feat.next_frame
            ps = nf - run.pending.shape[1]  # feature frame index of pending[0]
            cut = None if u is None or s.input_closed else int(round(u * self.model_info.sample_rate / hop))
            if cut is not None and cut < nf:
                cut = max(cut, ps + (1 if run.pending.shape[1] else 0))  # frames before ps are encoded
                keeps.append(run.pending[:, cut - ps:])
                run.pending = run.pending[:, :cut - ps]
                restart_at.append(cut)
            else:
                keeps.append(None)
                restart_at.append(nf)
                if not s.input_closed:
                    feat = dataclasses.replace(s.feat)  # copy: the live state goes on
                    if cut is not None:  # end the copy's audio at the cut
                        n = int(round(u * self.model_info.sample_rate))
                        if n < feat.total_samples:
                            feat.audio = feat.audio[: max(0, n - feat.audio_start)]
                            feat.total_samples = n
                    need_tail.append((s, feat))
        if need_tail:
            tails = self.featurizer.finish_many([f for _, f in need_tail])
            for (s, _), tail in zip(need_tail, tails):
                self.runner.add_frames(s.run, tail)
        pieces: list[list[Piece]] = [[] for _ in states]
        eous = [False] * len(states)
        langs: list[Optional[str]] = [None] * len(states)
        errors: list[Optional[Exception]] = [None] * len(states)
        while True:
            todo = [i for i, s in enumerate(states) if errors[i] is None and s.run.pending.shape[1] > 0]
            if not todo:
                break
            outs = self.runner.step([states[i].run for i in todo], True)
            for i, o in zip(todo, outs):
                if isinstance(o, Exception):
                    errors[i] = o
                    continue
                up = self._update(o)
                pieces[i] += up.pieces
                eous[i] |= up.eou
                langs[i] = up.language or langs[i]
        results: list[Result] = []
        for i, s in enumerate(states):
            if errors[i] is not None:
                results.append(errors[i])
                continue
            run = s.run
            end = max(starts[i], run.frames_out * fs)
            # Start afresh where the live featurizer continues (its next frame), same time base.
            # Restart in steady state (zero history, as NeMo pads a short pre-encode cache), not
            # with a "first chunk": that step can't share the batch or the CUDA graph with the other
            # streams, so every turn end would add a slower extra step to a round.
            self.runner.restart(run)
            if keeps[i] is not None:
                self.runner.add_frames(run, keeps[i])
            # The zero frames fall in the part the encoder drops: its outputs start at restart_at.
            run.frames_out = restart_at[i] // self.model_info.subsampling_factor
            results.append(SttUpdate(start=starts[i], end=end, pieces=pieces[i], eou=eous[i], final=True,
                                     language=langs[i]))
        return results

    def warm_up(self, max_batch: int) -> None:
        self.runner.warm_up(max_batch)

    def describe(self) -> dict:
        return {**self.model_info.as_dict(), "cuda_graphs": self.cuda_graphs,
                "phrase_boosting": getattr(self, "boost", None)}

    @property
    def cuda_graphs(self) -> bool:
        return self.runner.graph_buckets is not None
