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
    prompt: Optional[int] = None  # language-prompt index (multilingual prompt models), else None


@dataclass
class StepOutput:
    tokens: list[int]  # new non-blank tokens, in order
    token_probs: list[float]  # probability of each new token
    token_frames: list[int]  # absolute encoder frame index of each new token
    frame_start: int  # absolute index of the first new encoder frame
    n_frames: int  # new encoder frames in this step


@dataclass
class _Shape:
    first_chunk: int
    shift: int
    pre_cache: int
    drop_extra: int


_DTYPES = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}


def prompt_dictionary(model) -> dict[str, int]:
    """Language code -> prompt index for a NeMo prompt-conditioned model, else {}."""
    defaults = model.cfg.get("model_defaults", None) or {}
    pd = defaults.get("prompt_dictionary", None) or {}
    if not pd:
        return {}
    if not (getattr(model, "concat", False) and hasattr(model, "prompt_kernel")):
        raise ValueError(
            f"{type(model).__name__} has a prompt_dictionary but no prompt projection (prompt_kernel); "
            "a NeMo version with EncDecRNNTBPEModelWithPrompt (>= 3.0) is needed to run it")
    return {str(k): int(v) for k, v in pd.items()}


def _decode(decoder, enc: torch.Tensor, enc_len: torch.Tensor, prev):
    """Label-looping RNNT decode of encoder output [B, D, T]. Returns (hyps, alignments, state).

    NeMo 2.x returns (hyps, alignments, state): alignments hold every step (blanks included) with
    labels / timestamps / logits. NeMo 3.x returns (hyps, state) and, with preserve_alignments,
    records every step (blanks included) with logits in hyps itself (transcript / timestamps /
    logits), so hyps serves as the alignments."""
    out = decoder(x=enc.transpose(1, 2), out_len=enc_len, prev_batched_state=prev)
    if len(out) == 3:
        return out
    hyps, state = out
    if getattr(hyps, "logits", None) is None or not getattr(hyps, "with_blank_steps", False):
        raise ValueError("NeMo decoder records no per-step logits: preserve_alignments=True is needed")
    return hyps, hyps, state


def graph_buckets(max_batch: int) -> list[int]:
    """Batch sizes we capture CUDA graphs for (1, 2, 4, 8, then every 8, then max_batch); a batch
    is padded up to the next one."""
    return [b for b in (1, 2, 4, 8) if b < max_batch] + list(range(16, max_batch, 8)) + [max_batch]


_GRAPH_POOLS: dict = {}
_SIDE_STREAMS: dict = {}


def _side_stream(device):
    """One warm-up stream per device: the allocator caches blocks per stream, so a new stream
    for every capture would keep its warm-up memory around for good."""
    key = str(device)
    if key not in _SIDE_STREAMS:
        _SIDE_STREAMS[key] = torch.cuda.Stream(device)
    return _SIDE_STREAMS[key]


def _graph_pool(device):
    """One memory pool shared by every encoder graph on a device (both models, all batch sizes),
    so their working memory is the largest graph's, not the sum. Safe because graphs never run
    concurrently (one scheduler thread) and every graph's output is used, or copied, before the
    next replay (`_EncoderGraph.run`)."""
    key = str(device)
    if key not in _GRAPH_POOLS:
        _GRAPH_POOLS[key] = torch.cuda.graph_pool_handle()
    return _GRAPH_POOLS[key]


class _EncoderGraph:
    """One steady-state encoder step (fixed input length) for a fixed batch size, captured as a
    CUDA graph. The encoder is launch-bound at our batch sizes, so replaying the whole step as
    one graph saves most of its time (Phase 4). Rows past the real batch are padding: they hold
    old values, which is fine because rows never mix."""

    def __init__(self, encoder, bucket: int, n_feat: int, n_in: int, drop_extra: int, device):
        self.encoder, self.drop_extra = encoder, drop_extra
        c1, c2, c3 = encoder.get_initial_cache_state(batch_size=bucket)
        self.x = torch.zeros(bucket, n_feat, n_in, device=device)
        self.x_len = torch.full((bucket,), n_in, dtype=torch.long, device=device)
        self.c1, self.c2, self.c3 = c1.clone(), c2.clone(), c3.clone()
        side = _side_stream(device)
        side.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side):  # warm-up outside the graph (cuDNN/cuBLAS choose kernels here)
            for _ in range(3):
                self._call()
        torch.cuda.current_stream(device).wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=_graph_pool(device)):
            self.out = self._call()
        torch.cuda.empty_cache()  # give back the warm-up's memory

    def _call(self):
        return self.encoder.cache_aware_stream_step(
            processed_signal=self.x, processed_signal_length=self.x_len, cache_last_channel=self.c1,
            cache_last_time=self.c2, cache_last_channel_len=self.c3, keep_all_outputs=False,
            drop_extra_pre_encoded=self.drop_extra)

    def run(self, x, c1, c2, c3):
        """Same result as the eager step for the first len(x) rows. The returned caches are copies
        (the graph's own buffers are overwritten by the next replay); enc/enc_len are not, so use
        them before the next replay."""
        b = x.shape[0]
        self.x[:b].copy_(x)
        self.c1[:, :b].copy_(c1)
        self.c2[:, :b].copy_(c2)
        self.c3[:b].copy_(c3)
        self.graph.replay()
        enc, enc_len, o1, o2, o3 = self.out
        return enc[:b], enc_len[:b], o1[:, :b].clone(), o2[:, :b].clone(), o3[:b].clone()


class ModelRunner:
    def __init__(self, model, precision: str = "fp32",
                 cuda_graphs: bool = False, max_batch: int = 64):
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
        self.n_feat = int(model.cfg.preprocessor.features)
        self.device = next(model.parameters()).device
        self.decoder = getattr(getattr(model.decoding, "decoding", None), "decoding_computer", None)
        if self.decoder is None or not getattr(self.decoder, "preserve_alignments", True):
            raise ValueError("need greedy_batch RNNT decoding (label looping) with preserve_alignments=True")
        # NeMo pre-allocates the CUDA-graph decoder's buffers (alignment logits included) for 375
        # encoder frames x max symbols per batch row: ~0.5 GB for Nemotron at 32 streams. Our steps
        # have at most a few frames; a longer input only re-captures once (need_reinit).
        if hasattr(self.decoder, "INITIAL_MAX_TIME"):
            self.decoder.INITIAL_MAX_TIME = 8
        # CUDA graphs for the steady-state encoder step (fp32 on CUDA only), one per batch-size
        # bucket, captured the first time a bucket is needed. None = disabled or capture failed.
        use = cuda_graphs and precision == "fp32" and self.device.type == "cuda"
        self.graph_buckets: Optional[list[int]] = graph_buckets(max_batch) if use else None
        self._graphs: dict[int, _EncoderGraph] = {}
        # Multilingual "prompt" models (NeMo EncDecRNNTBPEModelWithPrompt, e.g. Nemotron 3.5 ASR):
        # a one-hot language ID is concatenated to every encoder output frame and projected back
        # (model.prompt_kernel) before decoding. NeMo does this in forward() / conformer_stream_step
        # for ONE language per call; we call the encoder directly, so we do it here, per stream.
        self.prompt_dict: dict[str, int] = prompt_dictionary(model)
        self.num_prompts = int(getattr(model, "num_prompts", 0) or 0)

    # ---- state -------------------------------------------------------------------------------
    def new_state(self, prompt: Optional[int] = None) -> ModelStreamState:
        if self.prompt_dict and prompt is None:
            raise ValueError("this model needs a language prompt index for every stream")
        c1, c2, c3 = self.model.encoder.get_initial_cache_state(batch_size=1)
        return ModelStreamState(c1, c2, c3, pending=torch.zeros(self.n_feat, 0, device=self.device),
                                prompt=prompt)

    def reset_decoder(self, st: ModelStreamState) -> None:
        """Forget encoder + decoder context but keep the feature history and step timing.

        Used after a model's own <EOU>/<EOB> (that model family stops emitting otherwise).
        """
        st.cache_last_channel, st.cache_last_time, st.cache_last_channel_len = (
            self.model.encoder.get_initial_cache_state(batch_size=1)
        )
        st.dec = None

    def restart(self, st: ModelStreamState) -> int:
        """Fresh encoder + decoder context, continuing with normal steps: a zero pre-encode cache
        and (shift - first_chunk) zero frames in front of the new audio, so the next step is ready
        after first_chunk real frames, exactly as for a new stream (no extra wait), while it has
        the steady-state shape (batched with the other streams, CUDA graph). Returns the number
        of zero frames put in front."""
        self.reset_decoder(st)
        if not self.shape.pre_cache:
            st.pending, st.pre_cache, st.step = st.pending[:, :0], None, 0
            return 0
        pad = max(0, self.shape.shift - self.shape.first_chunk)
        st.pending = torch.zeros(self.n_feat, pad, device=self.device)
        st.pre_cache = torch.zeros(self.n_feat, self.shape.pre_cache, device=self.device)
        st.step = 1
        return pad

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
        takes = [0] * len(states)
        for i, (st, fin) in enumerate(zip(states, finals)):
            need, avail = self.frames_needed(st), st.pending.shape[1]
            take = min(need, avail) if fin else need
            if take <= 0 or (not fin and avail < need):
                outs[i] = StepOutput([], [], [], st.frames_out, 0)
                continue
            first = st.step == 0 or st.pre_cache is None
            # Same key -> same encoder arguments -> one batch. Normal steps have the same length
            # anyway; short final chunks (ends of input, flushes) differ and are zero-padded to the
            # longest, each with its own length (the encoder masks the padding).
            groups.setdefault((first, None if fin else take, fin), []).append(i)
            takes[i] = take
        for (first, _, fin), idx in groups.items():
            sts = [states[i] for i in idx]
            for i, out in zip(idx, self._step_group(sts, first, [takes[i] for i in idx], fin)):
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

    def _step_group(self, sts: list[ModelStreamState], first: bool, takes: list[int],
                    final: bool) -> list[StepOutput]:
        xs = []
        for st, take in zip(sts, takes):
            chunk = st.pending[:, :take]
            st.pending = st.pending[:, take:]
            if first:
                xs.append(chunk)
                continue
            pre = st.pre_cache
            if pre.shape[1] < self.shape.pre_cache:  # short first chunk (e.g. 80 ms steps): zeros, as NeMo does
                pad = pre.new_zeros(pre.shape[0], self.shape.pre_cache - pre.shape[1])
                pre = torch.cat([pad, pre], dim=1)
            xs.append(torch.cat([pre, chunk], dim=1))
        lens = [x.shape[1] for x in xs]
        longest = max(lens)
        x = torch.stack([torch.nn.functional.pad(x, (0, longest - x.shape[1])) for x in xs])  # [B, n_feat, T]
        b = len(sts)
        # caches: [layers, B, ...] for the two tensors, [B] for the lengths
        c1 = torch.cat([st.cache_last_channel for st in sts], dim=1)
        c2 = torch.cat([st.cache_last_time for st in sts], dim=1)
        c3 = torch.cat([st.cache_last_channel_len for st in sts], dim=0)
        graph = None if first or final else self._graph_for(b, x.shape[2])
        lengths = torch.tensor(lens, dtype=torch.long, device=self.device)
        with self._autocast():
            if graph is not None:
                enc, enc_len, c1, c2, c3 = graph.run(x, c1, c2, c3)
            else:
                enc, enc_len, c1, c2, c3 = self.model.encoder.cache_aware_stream_step(
                    processed_signal=x,
                    processed_signal_length=lengths,
                    cache_last_channel=c1, cache_last_time=c2, cache_last_channel_len=c3,
                    keep_all_outputs=final,
                    drop_extra_pre_encoded=0 if first else self.shape.drop_extra,
                )
            if self.prompt_dict:
                enc = self._apply_prompts(enc, sts)
            prev = [st.dec for st in sts]
            merged = self.decoder.merge_to_batched_state(prev) if any(d is not None for d in prev) else None
            if merged is not None:
                # Keep alignment timestamps relative to this chunk. (NeMo 2.5.0 offsets them by the
                # previous decoded length: added in the torch path, SUBTRACTED in the CUDA-graph path.)
                # We count frames ourselves (frames_out). merged is our own freshly stacked copy.
                merged.decoded_lengths.zero_()
            hyps, ali, state = _decode(self.decoder, enc, enc_len, merged)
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

    def _apply_prompts(self, enc: torch.Tensor, sts: list[ModelStreamState]) -> torch.Tensor:
        """enc [B, D, T] -> same shape, each row conditioned on its stream's language. Same maths
        as NeMo's EncDecRNNTBPEModelWithPrompt.forward, with one prompt index per row."""
        idx = torch.tensor([st.prompt for st in sts], dtype=torch.long, device=enc.device)
        x = enc.transpose(1, 2)  # [B, T, D]
        onehot = torch.nn.functional.one_hot(idx, self.num_prompts).to(x.dtype)  # [B, P]
        prompt = onehot[:, None, :].expand(-1, x.shape[1], -1)
        out = self.model.prompt_kernel(torch.cat([x, prompt], dim=-1)).to(x.dtype)
        return out.transpose(1, 2)

    def _graph_for(self, b: int, n_in: int) -> Optional[_EncoderGraph]:
        """The captured graph for a steady-state batch of b streams (captured now if needed)."""
        if self.graph_buckets is None:
            return None
        bucket = next((k for k in self.graph_buckets if k >= b), None)
        if bucket is None:
            return None
        g = self._graphs.get(bucket)
        if g is None:
            try:
                g = _EncoderGraph(self.model.encoder, bucket, self.n_feat, n_in, self.shape.drop_extra, self.device)
            except Exception:  # noqa: BLE001 - fall back to the eager encoder for good
                log.exception("CUDA graph capture failed for batch %d; using the eager encoder", bucket)
                self.graph_buckets = None
                self._graphs.clear()
                return None
            self._graphs[bucket] = g
        return g

    def warm_up(self, up_to: int) -> None:
        """Do the one-time GPU setup for batches of up to `up_to` streams now (server start), so
        live rounds never pay for it:
        - NeMo's CUDA-graph RNNT decoder re-captures its graphs (~0.8 s per model on the dev
          laptop) whenever a batch is LARGER than any before; run it once at the largest size.
        - capture our encoder graphs for every bucket up to `up_to` (if enabled)."""
        up_to = max(1, up_to)
        with torch.inference_mode():
            d_model = int(self.model.cfg.encoder.d_model)
            enc = torch.zeros(up_to, d_model, 2, device=self.device)
            self.decoder(x=enc.transpose(1, 2), out_len=torch.full((up_to,), 2, device=self.device),
                         prev_batched_state=None)
            if self.graph_buckets is None:
                return
            n_in = self.shape.pre_cache + self.shape.shift
            for k in self.graph_buckets:
                self._graph_for(k, n_in)
                if k >= up_to:
                    break

    def _collect(self, hyps, ali, enc_len: torch.Tensor, frame0s: list[int]):
        """Split batched decoder output into one StepOutput per stream.

        `ali` holds one entry per (frame, emitted label) in time order, blanks included:
        timestamps [B, L] (frame within this chunk), labels [B, L], logits [B, L, V+1].
        Returns (one StepOutput or Exception per stream, encoder frames per stream).
        """
        n = ali.current_lengths
        width = max(int(n.max()), 1)
        logp = torch.log_softmax(ali.logits[:, :width].float(), dim=-1)  # log domain: no float32 underflow
        labels = (ali.labels if hasattr(ali, "labels") else ali.transcript)[:, :width]
        tok_logp = logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        cols = [labels, ali.timestamps[:, :width], tok_logp]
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
        ys = [t for t in h_tok[i, : h_len[i]].tolist() if t != self.blank_id]  # NeMo 3: blank steps included
        if ys != tokens:  # a disagreement would silently corrupt transcripts
            raise RuntimeError(f"alignment tokens {tokens} != transcript {ys}")
        if k and (ts.min() < 0 or ts.max() >= n_frames):
            raise RuntimeError(f"alignment frames {ts.tolist()} outside this step's {n_frames} frames")
        return StepOutput(
            tokens=tokens,
            token_probs=np.exp(lp[keep]).astype(float).tolist(),
            token_frames=(frame0 + ts[keep]).astype(int).tolist(),
            frame_start=frame0,
            n_frames=n_frames,
        )
