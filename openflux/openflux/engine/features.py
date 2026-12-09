"""Incremental log-mel features that match NeMo's offline preprocessor exactly.

NeMo's offline featurizer (center=True STFT, constant padding) puts frame k on
samples [k*hop - n_fft/2, k*hop + n_fft/2), zero beyond the signal edges, and
produces len(audio) // hop frames. So frame k can be computed as soon as
k*hop + n_fft/2 samples have arrived (16 ms of lookahead at 16 kHz). We recompute
only the frames that just became computable, from a short window of recent audio,
by running the model's own preprocessor on that window and keeping interior frames.

Valid only for configs without per-utterance normalisation, dither (eval mode) or
pre-emphasis; `check_supported` enforces that.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

_MARGIN = 2  # extra frames computed on the left so the kept frames never touch segment edges


def check_supported(preprocessor_cfg) -> None:
    get = preprocessor_cfg.get
    problems = []
    if str(get("normalize", "NA")) not in ("NA", "None", "none"):
        problems.append(f"normalize={get('normalize')}")
    if get("preemph", None):
        problems.append(f"preemph={get('preemph')}")
    if get("exact_pad", False):
        problems.append("exact_pad=True")
    if int(get("frame_splicing", 1) or 1) != 1:
        problems.append("frame_splicing")
    if problems:
        raise ValueError(f"Incremental features unsupported for this preprocessor: {', '.join(problems)}")


@dataclass
class FeatureState:
    """Per-stream featurizer state."""

    audio: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    audio_start: int = 0  # absolute index (in samples) of audio[0]
    total_samples: int = 0  # samples received so far
    next_frame: int = 0  # absolute index of the next frame to emit
    finished: bool = False


class StreamingFeaturizer:
    """Shared, stateless-per-stream wrapper around a NeMo AudioToMelSpectrogramPreprocessor."""

    def __init__(self, preprocessor: torch.nn.Module, preprocessor_cfg, device: str):
        check_supported(preprocessor_cfg)
        self.pre = preprocessor.eval()  # eval: disables dither
        self.device = device
        fb = self.pre.featurizer
        self.hop = int(fb.hop_length)
        self.half = int(fb.n_fft) // 2
        self.n_feat = int(preprocessor_cfg.features)
        self.sample_rate = int(preprocessor_cfg.get("sample_rate", 16000))

    def new_state(self) -> FeatureState:
        return FeatureState()

    def _computable_until(self, st: FeatureState) -> int:
        """Exclusive end frame index computable with the audio received so far."""
        if st.finished:
            return st.total_samples // self.hop  # offline frame count
        if st.total_samples < self.half:
            return 0
        return min((st.total_samples - self.half) // self.hop + 1, st.total_samples // self.hop)

    def push(self, st: FeatureState, samples: np.ndarray) -> torch.Tensor:
        """Add float32 mono samples in [-1, 1]; return newly computable frames [n_feat, n]."""
        if st.finished:
            raise RuntimeError("stream already finished")
        if samples.size:
            st.audio = np.concatenate([st.audio, samples.astype(np.float32, copy=False)])
            st.total_samples += samples.size
        return self._emit(st)

    def finish(self, st: FeatureState) -> torch.Tensor:
        """End of stream: return the remaining frames (right edge zero-padded, as offline)."""
        st.finished = True
        return self._emit(st)

    @torch.inference_mode()
    def _emit(self, st: FeatureState) -> torch.Tensor:
        a, b = st.next_frame, self._computable_until(st)
        if b <= a:
            return torch.zeros(self.n_feat, 0, device=self.device)

        seg_start = (a - _MARGIN) * self.hop
        seg_end = (b - 1) * self.hop + self.half
        seg = np.zeros(seg_end - seg_start, dtype=np.float32)
        # copy the part of the segment we actually have audio for (zeros elsewhere = offline padding)
        lo = max(seg_start, st.audio_start)
        hi = min(seg_end, st.audio_start + st.audio.size)
        if hi > lo:
            seg[lo - seg_start: hi - seg_start] = st.audio[lo - st.audio_start: hi - st.audio_start]

        x = torch.from_numpy(seg).to(self.device).unsqueeze(0)
        feats, _ = self.pre(input_signal=x, length=torch.tensor([x.shape[1]], device=self.device))
        out = feats[0, :, _MARGIN: _MARGIN + (b - a)].clone()

        st.next_frame = b
        # keep only the audio still needed by future frames
        keep_from = max(0, (b - _MARGIN) * self.hop - self.half)
        if keep_from > st.audio_start:
            st.audio = st.audio[keep_from - st.audio_start:]
            st.audio_start = keep_from
        return out
