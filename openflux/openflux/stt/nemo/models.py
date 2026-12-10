"""Loading, inspecting and warming up NeMo cache-aware streaming models (NeMo adapter).

The model objects returned here hold NO per-stream state: callers own the
encoder caches (see get_initial_cache_state) and pass them in on every step.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import torch

log = logging.getLogger(__name__)


def resolve_device(requested: str) -> str:
    if requested.startswith("cuda"):
        try:
            if not torch.cuda.is_available():
                raise RuntimeError("torch.cuda.is_available() is False")
            torch.zeros(1, device=requested)  # catches "no kernel image" on unsupported GPUs
        except Exception as e:  # noqa: BLE001
            log.warning("CUDA requested but unusable (%s); falling back to CPU", e)
            return "cpu"
    return requested


def _has_c_compiler() -> bool:
    import os
    import shutil

    return bool(os.environ.get("CC") and shutil.which(os.environ["CC"])) or any(
        shutil.which(c) for c in ("cc", "gcc", "clang"))


def boost_phrases_from(phrases: str, path: str) -> list[str]:
    """Phrases from a comma-separated list and/or a file (one per line, # comments), deduplicated."""
    out = [p.strip() for p in phrases.split(",")]
    if path:
        with open(path, encoding="utf-8") as f:
            out += [line.split("#", 1)[0].strip() for line in f]
    seen, res = set(), []
    for p in out:
        if p and p.lower() not in seen:
            seen.add(p.lower())
            res.append(p)
    return res


def load_model(name: str, device: str, att_context_size: Optional[list[int]] = None,
               boost_phrases: Optional[list[str]] = None, boost_alpha: float = 0.5,
               boost_score: float = 1.0):
    """Load a NeMo ASR model (HF name or local .nemo), in eval mode, greedy decoding.

    `boost_phrases`: words/phrases the decoder should favour (NeMo GPU phrase boosting: a token
    tree added to the RNNT logits inside the label-looping decoder, per stream; `boost_alpha`
    weights it, `boost_score` is the bonus per matching token)."""
    import nemo.collections.asr as nemo_asr
    from omegaconf import open_dict

    from openflux.logs import adopt_logger

    adopt_logger("nemo_logger")  # its INFO lines are multi-line config dumps; keep warnings, as JSON

    map_location = torch.device(device)
    if name.endswith(".nemo"):
        model = nemo_asr.models.ASRModel.restore_from(name, map_location=map_location)
    else:
        model = nemo_asr.models.ASRModel.from_pretrained(name, map_location=map_location)

    # Hybrid RNNT/CTC models: always use the RNNT head.
    if hasattr(model, "cur_decoder") and model.cur_decoder != "rnnt":
        model.change_decoding_strategy(decoder_type="rnnt")

    if att_context_size is not None and hasattr(model.encoder, "set_default_att_context_size"):
        model.encoder.set_default_att_context_size(att_context_size=att_context_size)

    decoding_cfg = model.cfg.decoding
    with open_dict(decoding_cfg):
        decoding_cfg.strategy = "greedy_batch"
        decoding_cfg.preserve_alignments = True  # needed for per-frame <EOU> probability / word confidences
        decoding_cfg.compute_timestamps = False
        decoding_cfg.fused_batch_size = -1
        if "greedy" in decoding_cfg:
            decoding_cfg.greedy.max_symbols = 10
            if boost_phrases:
                # The Triton kernel runs inside NeMo's CUDA-graph decoder; Triton needs a C compiler
                # to build its launcher. Without one: the PyTorch kernel, which can't be captured,
                # so the decoder runs without CUDA graphs (slower).
                triton = _has_c_compiler()
                if not triton:
                    log.warning("phrase boosting without a C compiler: decoder runs without CUDA graphs")
                    decoding_cfg.greedy.use_cuda_graph_decoder = False
                decoding_cfg.greedy.boosting_tree = {
                    "key_phrases_list": list(boost_phrases), "context_score": float(boost_score),
                    "depth_scaling": 1.0, "use_triton": triton}
                decoding_cfg.greedy.boosting_tree_alpha = float(boost_alpha)
                log.info("phrase boosting: %d phrases, alpha %.2f", len(boost_phrases), boost_alpha)
    model.change_decoding_strategy(decoding_cfg)

    model.eval()
    model.freeze()
    return model


@dataclass
class ModelInfo:
    name: str
    model_class: str
    params_millions: float
    decoder: str
    vocab_size: int
    special_tokens: list[str]
    has_eou_token: bool
    sample_rate: int
    window_stride_s: float
    subsampling_factor: int
    att_context_size: Any
    att_context_options: Any
    att_context_style: Any
    chunk_ms_per_option: dict[str, int] = field(default_factory=dict)
    cache_bytes_per_stream: int = 0
    cache_shapes: list[list[int]] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def _vocab(model) -> list[str]:
    tok = model.tokenizer
    vocab = getattr(tok, "vocab", None)
    if vocab is None:
        return []
    return list(vocab) if not isinstance(vocab, dict) else list(vocab.keys())


def inspect_model(name: str, model) -> ModelInfo:
    cfg = model.cfg
    vocab = _vocab(model)
    specials = sorted({t for t in vocab if t.startswith("<") and t.endswith(">")})

    enc_cfg = cfg.encoder
    raw = enc_cfg.get("att_context_size", None)
    options: Optional[list[list[int]]] = None
    if raw is not None:
        raw = list(raw)
        # Multi-lookahead models list several [left, right] pairs; single-lookahead ones give one pair.
        options = [[int(x) for x in o] for o in raw] if raw and hasattr(raw[0], "__len__") else [[int(x) for x in raw]]
    current = list(getattr(model.encoder, "att_context_size", []) or [])

    stride = float(cfg.preprocessor.window_stride)
    sub = int(enc_cfg.subsampling_factor)
    frame_ms = round(stride * sub * 1000)
    chunk_ms: dict[str, int] = {}
    if options:
        for left, right in options:
            chunk_ms[f"[{left},{right}]"] = (right + 1) * frame_ms

    cache = model.encoder.get_initial_cache_state(batch_size=1)
    tensors = [t for t in cache if isinstance(t, torch.Tensor)]
    cache_bytes = sum(t.numel() * t.element_size() for t in tensors)

    return ModelInfo(
        name=name,
        model_class=type(model).__name__,
        params_millions=round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        decoder="rnnt" if hasattr(model, "joint") else "ctc",
        vocab_size=len(vocab),
        special_tokens=specials,
        has_eou_token="<EOU>" in vocab,
        sample_rate=int(cfg.preprocessor.get("sample_rate", cfg.get("sample_rate", 16000))),
        window_stride_s=stride,
        subsampling_factor=sub,
        att_context_size=current,
        att_context_options=options,
        att_context_style=enc_cfg.get("att_context_style", None),
        chunk_ms_per_option=chunk_ms,
        cache_bytes_per_stream=cache_bytes,
        cache_shapes=[list(t.shape) for t in tensors],
    )


def warmup(model, steps: int = 3) -> float:
    """Run a few cache-aware streaming steps on silence. Returns mean step time (ms)."""
    from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer

    sr = int(model.cfg.preprocessor.get("sample_rate", 16000))
    buf = CacheAwareStreamingAudioBuffer(model=model, online_normalization=False, pad_and_drop_preencoded=False)
    buf.append_audio(torch.zeros(sr * 2).numpy(), stream_id=-1)
    c_ch, c_t, c_len = model.encoder.get_initial_cache_state(batch_size=1)
    prev_hyp, pred_out, times = None, None, []
    for step, (chunk, lengths) in enumerate(iter(buf)):
        if step >= steps:
            break
        t0 = time.perf_counter()
        with torch.inference_mode():
            pred_out, _, c_ch, c_t, c_len, prev_hyp = model.conformer_stream_step(
                processed_signal=chunk,
                processed_signal_length=lengths,
                cache_last_channel=c_ch,
                cache_last_time=c_t,
                cache_last_channel_len=c_len,
                keep_all_outputs=False,
                previous_hypotheses=prev_hyp,
                previous_pred_out=pred_out,
                drop_extra_pre_encoded=0 if step == 0 else model.encoder.streaming_cfg.drop_extra_pre_encoded,
                return_transcription=True,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return sum(times[1:] or times) / len(times[1:] or times)


def load(name: str, device: str, att_context_size: Optional[list[int]] = None, **boost):
    """Load, inspect and warm up one model. Returns (model, ModelInfo, device actually used)."""
    device = resolve_device(device)
    t0 = time.perf_counter()
    model = load_model(name, device, att_context_size=att_context_size, **boost)
    info = inspect_model(name, model)
    step_ms = warmup(model)
    log.info("model %s loaded in %.1fs on %s; warm step %.1f ms", name, time.perf_counter() - t0, device, step_ms)
    return model, info, device
