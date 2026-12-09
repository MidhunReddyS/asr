"""Loading, inspecting and warming up NeMo cache-aware streaming models.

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


def load_model(name: str, device: str, att_context_size: Optional[list[int]] = None):
    """Load a NeMo ASR model (HF name or local .nemo), in eval mode, greedy decoding."""
    import nemo.collections.asr as nemo_asr
    from omegaconf import open_dict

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


@dataclass
class LoadedModels:
    asr: Any
    eou: Any
    asr_info: ModelInfo
    eou_info: ModelInfo
    device: str


def load_all(asr_name: str, eou_name: str, device: str,
             asr_att_context: Optional[list[int]] = None) -> LoadedModels:
    device = resolve_device(device)
    out = {}
    # The EOU model only supports its trained [70,1]; leave it at its default.
    for role, name, att in (("asr", asr_name, asr_att_context), ("eou", eou_name, None)):
        t0 = time.perf_counter()
        model = load_model(name, device, att_context_size=att)
        info = inspect_model(name, model)
        step_ms = warmup(model)
        log.info("%s model %s loaded in %.1fs on %s; warm step %.1f ms", role, name,
                 time.perf_counter() - t0, device, step_ms)
        out[role] = (model, info)
    return LoadedModels(asr=out["asr"][0], eou=out["eou"][0], asr_info=out["asr"][1],
                        eou_info=out["eou"][1], device=device)
