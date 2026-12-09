"""Runs cache-aware streaming steps for many streams on one shared, stateless model.

All per-stream data lives in `ModelStreamState`; the model object is never mutated
per stream. `step()` stacks the states that need the same input shape (first step,
steady state, or a short final chunk) along the batch dimension and runs each such
group as ONE encoder step + ONE batched greedy RNNT decode (Phase 4).

We call the encoder and NeMo's label-looping decoding computer directly rather than
`conformer_stream_step`: NeMo's conversion of batched results into per-stream
Hypothesis objects loops over streams in Python with several GPU syncs each, which
made decoding grow ~12x from 1 to 8 streams. Here tokens, token probabilities and
the per-frame <EOU> log-prob are read from the batched alignment tensors in one
vectorized pass on the GPU, then copied to the CPU once.
"""

from __future__ import annotations

import logging
import contextlib
from dataclasses import dataclass
from typing import Optional, Sequence, Union

import numpy as np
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
    dec: object = None  # RNNT decoder state (NeMo LabelLoopingStateItem); None = start of sequence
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


_DTYPES = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}


class ModelRunner:
    def __init__(self, model, watch_token: Optional[str] = None, precision: str = "fp32"):
        if precision not in _DTYPES:
            raise ValueError(f"precision must be one of {sorted(_DTYPES)}, got {precision!r}")
        self.model = model
        self.precision = precision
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
        self.decoder = getattr(getattr(model.decoding, "decoding", None), "decoding_computer", None)
        if self.decoder is None or not getattr(self.decoder, "preserve_alignments", True):
            raise ValueError("need greedy_batch RNNT decoding (label looping) with preserve_alignments=True")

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
        st.dec = None

    def add_frames(self, st: ModelStreamState, frames: torch.Tensor) -> None:
        if frames.shape[1]:
            st.pending = torch.cat([st.pending, frames.to(self.device)], dim=1)

    def frames_needed(self, st: ModelStreamState) -> int:
        return self.shape.first_chunk if st.step == 0 else self.shape.shift

    def ready(self, st: ModelStreamState) -> bool:
        return st.pending.shape[1] >= self.frames_needed(st)

    # ---- inference ---------------------------------------------------------------------------
    @torch.inference_mode()
    def step(self, states: Sequence[ModelStreamState],
             final: Union[bool, Sequence[bool]] = False) -> list[StepOutput]:
        """Run one step for each state, batched. `final` (one flag, or one per state) allows a
        short last chunk. Returns one StepOutput per state, in order; a stream whose own output
        is inconsistent gets an Exception in its place instead (its state is then unusable). An
        error in the shared GPU work raises and leaves every state in the batch unusable."""
        self._ensure_eval()
        finals = [bool(final)] * len(states) if isinstance(final, bool) else [bool(f) for f in final]
        outs: list[Optional[StepOutput]] = [None] * len(states)
        groups: dict[tuple, list[int]] = {}
        for i, (st, fin) in enumerate(zip(states, finals)):
            need, avail = self.frames_needed(st), st.pending.shape[1]
            take = min(need, avail) if fin else need
            if take <= 0 or (not fin and avail < need):
                outs[i] = StepOutput([], [], [], st.frames_out, 0)
                continue
            first = st.step == 0 or st.pre_cache is None
            # Same key -> same input length and encoder arguments -> one batch.
            groups.setdefault((first, take, fin), []).append(i)
        for (first, take, fin), idx in groups.items():
            for i, out in zip(idx, self._step_group([states[i] for i in idx], first, take, fin)):
                outs[i] = out
        return outs  # type: ignore[return-value]

    def _ensure_eval(self) -> None:
        """Dropout must be off. NeMo's transcribe() leaves encoder/decoder/joint in train mode
        (its "unfreeze" calls .train()), which silently made streaming output random (Phase 1)."""
        m = self.model
        if any(getattr(m, n).training for n in ("encoder", "decoder", "joint", "preprocessor") if hasattr(m, n)):
            log.warning("model was in training mode (dropout on); switching back to eval")
            m.eval()

    def _autocast(self):
        dtype = _DTYPES[self.precision]
        if dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type=torch.device(self.device).type, dtype=dtype)

    def _step_group(self, sts: list[ModelStreamState], first: bool, take: int, final: bool) -> list[StepOutput]:
        xs = []
        for st in sts:
            chunk = st.pending[:, :take]
            st.pending = st.pending[:, take:]
            xs.append(chunk if first else torch.cat([st.pre_cache, chunk], dim=1))
        x = torch.stack(xs)  # [B, n_feat, T]
        b = len(sts)
        with self._autocast():
            enc, enc_len, c1, c2, c3 = self.model.encoder.cache_aware_stream_step(
                processed_signal=x,
                processed_signal_length=torch.full((b,), x.shape[2], dtype=torch.long, device=self.device),
                # caches: [layers, B, ...] for the two tensors, [B] for the lengths
                cache_last_channel=torch.cat([st.cache_last_channel for st in sts], dim=1),
                cache_last_time=torch.cat([st.cache_last_time for st in sts], dim=1),
                cache_last_channel_len=torch.cat([st.cache_last_channel_len for st in sts], dim=0),
                keep_all_outputs=final,
                drop_extra_pre_encoded=0 if first else self.shape.drop_extra,
            )
            prev = [st.dec for st in sts]
            merged = self.decoder.merge_to_batched_state(prev) if any(d is not None for d in prev) else None
            if merged is not None:
                # Keep alignment timestamps relative to this chunk. (NeMo 2.5.0 offsets them by the
                # previous decoded length: added in the torch path, SUBTRACTED in the CUDA-graph path.)
                # We count frames ourselves (frames_out). merged is our own freshly stacked copy.
                merged.decoded_lengths.zero_()
            hyps, ali, state = self.decoder(x=enc.transpose(1, 2), out_len=enc_len, prev_batched_state=merged)
        if self.precision != "fp32":  # keep the stored caches in fp32 so batches never mix dtypes
            c1, c2 = c1.float(), c2.float()
        outs, n_frames = self._collect(hyps, ali, enc_len, [st.frames_out for st in sts])
        for k, (st, dec) in enumerate(zip(sts, self.decoder.split_batched_state(state))):
            # Views into the batch tensors; the next step's torch.cat / stack copies them out.
            st.cache_last_channel, st.cache_last_time = c1[:, k:k + 1], c2[:, k:k + 1]
            st.cache_last_channel_len = c3[k:k + 1]
            st.pre_cache = xs[k][:, -self.shape.pre_cache:] if self.shape.pre_cache else None
            st.step += 1
            st.dec = dec
            st.frames_out += int(n_frames[k])
        return outs

    def _collect(self, hyps, ali, enc_len: torch.Tensor, frame0s: list[int]):
        """Split batched decoder output into one StepOutput per stream.

        `ali` holds one entry per (frame, emitted label) in time order, blanks included:
        timestamps [B, L] (frame within this chunk), labels [B, L], logits [B, L, V+1].
        Returns (one StepOutput or Exception per stream, encoder frames per stream).
        """
        n = ali.current_lengths
        width = max(int(n.max()), 1)
        logp = torch.log_softmax(ali.logits[:, :width].float(), dim=-1)  # log domain: no float32 underflow
        labels = ali.labels[:, :width]
        tok_logp = logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        cols = [labels, ali.timestamps[:, :width], tok_logp]
        if self.watch_id is not None:
            cols.append(logp[..., self.watch_id])
        # one device->host copy for the whole batch
        cpu = [t.cpu().numpy() for t in cols]
        n, enc_len = n.cpu().numpy(), enc_len.cpu().numpy()
        h_len, h_tok = hyps.current_lengths.cpu().numpy(), hyps.transcript.cpu().numpy()

        outs: list = []
        for i, frame0 in enumerate(frame0s):
            try:
                outs.append(self._collect_one(i, frame0, int(n[i]), int(enc_len[i]), cpu, h_len, h_tok))
            except Exception as e:  # noqa: BLE001 - fail this stream only
                outs.append(e)
        return outs, enc_len

    def _collect_one(self, i, frame0, k, n_frames, cpu, h_len, h_tok) -> StepOutput:
        lab, ts, lp = cpu[0][i, :k], cpu[1][i, :k], cpu[2][i, :k]
        keep = lab != self.blank_id
        tokens = lab[keep].tolist()
        # Alignments are the source of truth; cross-check with the decoder's own transcript.
        ys = h_tok[i, : h_len[i]].tolist()
        if ys != tokens:  # a disagreement would silently corrupt transcripts
            raise RuntimeError(f"alignment tokens {tokens} != transcript {ys}")
        if k and (ts.min() < 0 or ts.max() >= n_frames):
            raise RuntimeError(f"alignment frames {ts.tolist()} outside this step's {n_frames} frames")
        watch = None
        if self.watch_id is not None:
            w = np.full(n_frames, -np.inf, dtype=np.float32)
            np.maximum.at(w, ts, cpu[3][i, :k])
            watch = torch.from_numpy(w)
        return StepOutput(
            tokens=tokens,
            token_probs=np.exp(lp[keep]).astype(float).tolist(),
            token_frames=(frame0 + ts[keep]).astype(int).tolist(),
            frame_start=frame0,
            n_frames=n_frames,
            watch_logprobs=watch,
        )
