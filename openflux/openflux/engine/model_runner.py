"""Runs cache-aware streaming steps for many streams on one shared, stateless model.

All per-stream data lives in `ModelStreamState`; the model object is never mutated
per stream. Phase 1 runs each stream as its own batch of 1; Phase 4 will stack
states that are on the same step shape into one batch.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import torch

log = logging.getLogger(__name__)


@dataclass
class ModelStreamState:
    cache_last_channel: torch.Tensor
    cache_last_time: torch.Tensor
    cache_last_channel_len: torch.Tensor
    pending: torch.Tensor  # [n_feat, n] feature frames received but not yet encoded
    pre_cache: Optional[torch.Tensor] = None  # last frames of the previous input (pre-encode cache)
    step: int = 0
    hyp: object = None  # NeMo Hypothesis carrying only the decoder state (tokens are moved out each step)
    frames_out: int = 0  # encoder frames produced so far (80 ms each)


@dataclass
class StepOutput:
    tokens: list[int]  # new non-blank tokens, in order
    token_probs: list[float]  # probability of each new token
    token_frames: list[int]  # absolute encoder frame index of each new token
    frame_start: int  # absolute index of the first new encoder frame
    n_frames: int  # new encoder frames in this step
    watch_logprobs: Optional[torch.Tensor] = None  # [n_frames] per-frame log-prob of `watch_token` (e.g. <EOU>)


@dataclass
class _Shape:
    first_chunk: int
    shift: int
    pre_cache: int
    drop_extra: int


class ModelRunner:
    def __init__(self, model, watch_token: Optional[str] = None):
        self.model = model
        sc = model.encoder.streaming_cfg
        pick = lambda v, i: v[i] if isinstance(v, (list, tuple)) else v  # noqa: E731
        self.shape = _Shape(
            first_chunk=int(pick(sc.chunk_size, 0)),
            shift=int(pick(sc.shift_size, 1)),
            pre_cache=int(pick(sc.pre_encode_cache_size, 1)),
            drop_extra=int(sc.drop_extra_pre_encoded),
        )
        vocab = model.tokenizer.vocab
        self.blank_id = len(vocab)
        self.watch_id = vocab.index(watch_token) if watch_token else None
        self.n_feat = int(model.cfg.preprocessor.features)
        self.device = next(model.parameters()).device

    # ---- state -------------------------------------------------------------------------------
    def new_state(self) -> ModelStreamState:
        c1, c2, c3 = self.model.encoder.get_initial_cache_state(batch_size=1)
        return ModelStreamState(c1, c2, c3, pending=torch.zeros(self.n_feat, 0, device=self.device))

    def reset_decoder(self, st: ModelStreamState) -> None:
        """Forget encoder + decoder context but keep the feature history and step timing.

        Used for the EOU model after each end of turn (it stops emitting otherwise).
        """
        st.cache_last_channel, st.cache_last_time, st.cache_last_channel_len = (
            self.model.encoder.get_initial_cache_state(batch_size=1)
        )
        st.hyp = None

    def add_frames(self, st: ModelStreamState, frames: torch.Tensor) -> None:
        if frames.shape[1]:
            st.pending = torch.cat([st.pending, frames.to(self.device)], dim=1)

    def frames_needed(self, st: ModelStreamState) -> int:
        return self.shape.first_chunk if st.step == 0 else self.shape.shift

    def ready(self, st: ModelStreamState) -> bool:
        return st.pending.shape[1] >= self.frames_needed(st)

    # ---- inference ---------------------------------------------------------------------------
    @torch.inference_mode()
    def step(self, states: list[ModelStreamState], final: bool = False) -> list[StepOutput]:
        """Run one step for each state. With final=True, a short last chunk is allowed."""
        self._ensure_eval()
        return [self._step_one(st, final) for st in states]

    def _ensure_eval(self) -> None:
        """Dropout must be off. NeMo's transcribe() leaves encoder/decoder/joint in train mode
        (its "unfreeze" calls .train()), which silently made streaming output random (Phase 1)."""
        m = self.model
        if any(getattr(m, n).training for n in ("encoder", "decoder", "joint", "preprocessor") if hasattr(m, n)):
            log.warning("model was in training mode (dropout on); switching back to eval")
            m.eval()

    def _step_one(self, st: ModelStreamState, final: bool) -> StepOutput:
        need = self.frames_needed(st)
        take = min(need, st.pending.shape[1]) if final else need
        if take <= 0 or (not final and st.pending.shape[1] < need):
            return StepOutput([], [], [], st.frames_out, 0)

        chunk = st.pending[:, :take]
        st.pending = st.pending[:, take:]
        x = chunk if (st.step == 0 or st.pre_cache is None) else torch.cat([st.pre_cache, chunk], dim=1)
        drop = 0 if st.step == 0 else self.shape.drop_extra

        _, _, c1, c2, c3, hyps = self.model.conformer_stream_step(
            processed_signal=x.unsqueeze(0),
            processed_signal_length=torch.tensor([x.shape[1]], device=self.device),
            cache_last_channel=st.cache_last_channel,
            cache_last_time=st.cache_last_time,
            cache_last_channel_len=st.cache_last_channel_len,
            keep_all_outputs=final,
            previous_hypotheses=[st.hyp] if st.hyp is not None else None,
            previous_pred_out=None,
            drop_extra_pre_encoded=drop,
            return_transcription=True,
        )
        st.cache_last_channel, st.cache_last_time, st.cache_last_channel_len = c1, c2, c3
        st.pre_cache = x[:, -self.shape.pre_cache:] if self.shape.pre_cache else None
        st.step += 1

        hyp = hyps[0]
        out = self._collect(hyp, st.frames_out)
        st.frames_out += out.n_frames
        self._strip(hyp)
        st.hyp = hyp
        return out

    def _collect(self, hyp, frame0: int) -> StepOutput:
        """Read this step's tokens and per-frame scores out of the hypothesis alignments."""
        frames = hyp.alignments or []
        tokens, probs, tok_frames, watch = [], [], [], []
        for f, entries in enumerate(frames):
            if not entries:
                watch.append(float("-inf"))
                continue
            logits = torch.stack([e[0] for e in entries]).float()
            logp = torch.log_softmax(logits, dim=-1)  # log domain: tiny probabilities underflow in float32
            ids = [int(e[1]) for e in entries]
            for k, tid in enumerate(ids):
                if tid != self.blank_id:
                    tokens.append(tid)
                    probs.append(float(logp[k, tid].exp()))
                    tok_frames.append(frame0 + f)
            if self.watch_id is not None:
                watch.append(float(logp[:, self.watch_id].max()))
        # Alignments are the source of truth; cross-check with y_sequence once per step.
        ys = hyp.y_sequence.tolist() if torch.is_tensor(hyp.y_sequence) else [int(t) for t in hyp.y_sequence]
        if ys != tokens:  # alignment/y_sequence disagreement would silently corrupt transcripts
            raise RuntimeError(f"alignment tokens {tokens} != y_sequence {ys}")
        return StepOutput(
            tokens=tokens,
            token_probs=probs,
            token_frames=tok_frames,
            frame_start=frame0,
            n_frames=len(frames),
            watch_logprobs=torch.tensor(watch) if self.watch_id is not None else None,
        )

    @staticmethod
    def _strip(hyp) -> None:
        """Drop everything but the decoder state, so memory stays flat on long streams."""
        hyp.y_sequence = hyp.y_sequence[:0]
        if hyp.timestamp is not None:
            hyp.timestamp = hyp.timestamp[:0]
        hyp.alignments = None
        hyp.frame_confidence = None
        hyp.text = None

