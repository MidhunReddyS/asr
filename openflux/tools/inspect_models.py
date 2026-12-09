"""Phase 0 spike: load each model, print its streaming properties, then stream a WAV through it.

    python tools/inspect_models.py --wav tests/data/two_turns.wav [--device cuda] [--model NAME ...]
            [--att-context 70,1]

NeMo models only. Answers: does the model emit <EOU>? which lookaheads exist? cache size per stream?
step latency? does streaming output match offline transcribe()?
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from openflux.config import Settings  # noqa: E402
from openflux.stt.nemo.models import inspect_model, load_model, resolve_device  # noqa: E402


def stream_file(model, audio, sr) -> tuple[str, list[str], list[float]]:
    """Stream audio through cache-aware steps. Returns (text, pieces incl. specials, step ms)."""
    from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer

    buf = CacheAwareStreamingAudioBuffer(model=model, online_normalization=False, pad_and_drop_preencoded=False)
    buf.append_audio(audio, stream_id=-1)
    c_ch, c_t, c_len = model.encoder.get_initial_cache_state(batch_size=1)
    prev_hyp, pred_out, times = None, None, []
    for step, (chunk, lengths) in enumerate(iter(buf)):
        t0 = time.perf_counter()
        with torch.inference_mode():
            pred_out, texts, c_ch, c_t, c_len, prev_hyp = model.conformer_stream_step(
                processed_signal=chunk,
                processed_signal_length=lengths,
                cache_last_channel=c_ch,
                cache_last_time=c_t,
                cache_last_channel_len=c_len,
                keep_all_outputs=buf.is_buffer_empty(),
                previous_hypotheses=prev_hyp,
                previous_pred_out=pred_out,
                drop_extra_pre_encoded=0 if step == 0 else model.encoder.streaming_cfg.drop_extra_pre_encoded,
                return_transcription=True,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)

    hyp = prev_hyp[0]
    ids = [int(t) for t in (hyp.y_sequence.tolist() if torch.is_tensor(hyp.y_sequence) else hyp.y_sequence)]
    pieces = model.tokenizer.ids_to_tokens(ids) if ids else []
    text = hyp.text if isinstance(hyp.text, str) else model.tokenizer.ids_to_text(ids)
    return text, pieces, times


def main() -> None:
    s = Settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--device", default=s.device)
    ap.add_argument("--model", nargs="*", default=[s.asr_model])
    ap.add_argument("--att-context", default=None, help="e.g. 70,1")
    args = ap.parse_args()

    device = resolve_device(args.device)
    att = [int(x) for x in args.att_context.split(",")] if args.att_context else None
    audio, sr = sf.read(args.wav, dtype="float32")
    print(f"device={device} wav={args.wav} sr={sr} dur={len(audio)/sr:.2f}s torch={torch.__version__}")

    for name in args.model:
        print("=" * 80)
        if torch.cuda.is_available() and device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        model = load_model(name, device, att_context_size=att)
        load_s = time.perf_counter() - t0
        info = inspect_model(name, model).as_dict()
        info["load_seconds"] = round(load_s, 1)
        print(json.dumps(info, indent=2, default=str))

        text, pieces, times = stream_file(model, audio, sr)
        specials = [p for p in pieces if p.startswith("<") and p.endswith(">")]
        warm = times[1:] or times
        print(f"STREAM text: {text!r}")
        print(f"STREAM specials emitted (in order): {specials}")
        print(f"STREAM steps={len(times)} mean={sum(warm)/len(warm):.1f}ms max={max(warm):.1f}ms")
        if device.startswith("cuda"):
            print(f"GPU peak memory: {torch.cuda.max_memory_allocated()/2**20:.0f} MiB")

        offline = model.transcribe([args.wav], batch_size=1, verbose=False)
        off = offline[0]
        off = off.text if hasattr(off, "text") else off
        print(f"OFFLINE text: {off!r}")

        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
