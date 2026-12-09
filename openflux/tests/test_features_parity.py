"""Incremental features must equal NeMo's offline features (needs nemo_toolkit; skipped otherwise)."""

import os

import pytest

nemo_asr = pytest.importorskip("nemo.collections.asr")
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from openflux.stt.nemo.features import StreamingFeaturizer  # noqa: E402

WAV = os.path.join(os.path.dirname(__file__), "data", "two_turns.wav")

# Same preprocessor settings as nemotron-speech-streaming-en-0.6b and parakeet_realtime_eou_120m-v1
CFG = OmegaConf.create({
    "_target_": "nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor",
    "sample_rate": 16000, "normalize": "NA", "window_size": 0.025, "window_stride": 0.01,
    "window": "hann", "features": 128, "n_fft": 512, "frame_splicing": 1, "dither": 1e-05, "pad_to": 0,
})


@pytest.fixture(scope="module")
def setup():
    pre = nemo_asr.models.ASRModel.from_config_dict(CFG).eval()
    audio, sr = sf.read(WAV, dtype="float32")
    assert sr == 16000
    with torch.inference_mode():
        x = torch.from_numpy(audio).unsqueeze(0)
        offline, n = pre(input_signal=x, length=torch.tensor([x.shape[1]]))
    return pre, audio, offline[0, :, : int(n[0])]


@pytest.mark.parametrize("packet", [160, 320, 1000, 2560, 7777])
def test_incremental_matches_offline(setup, packet):
    pre, audio, offline = setup
    fz = StreamingFeaturizer(pre, CFG, device="cpu")
    st = fz.new_state()
    chunks = [fz.push(st, audio[i: i + packet]) for i in range(0, len(audio), packet)]
    chunks.append(fz.finish(st))
    streamed = torch.cat(chunks, dim=1)
    assert streamed.shape == offline.shape
    assert torch.allclose(streamed, offline, atol=1e-4), (streamed - offline).abs().max()


def test_frames_arrive_with_16ms_lookahead(setup):
    pre, audio, _ = setup
    fz = StreamingFeaturizer(pre, CFG, device="cpu")
    st = fz.new_state()
    assert fz.push(st, audio[:2560]).shape[1] == 15  # 160 ms in: frames 0..14 (frame 15 needs +16 ms)
    assert fz.push(st, audio[2560:2560 + 96]).shape[1] == 1  # 2656 samples = 15*160 + 256 -> frame 15


def test_audio_buffer_stays_bounded(setup):
    pre, audio, _ = setup
    fz = StreamingFeaturizer(pre, CFG, device="cpu")
    st = fz.new_state()
    for i in range(0, len(audio), 2560):
        fz.push(st, audio[i: i + 2560])
    assert st.audio.size < 2560 + 1024


def test_push_many_matches_one_stream_at_a_time(setup):
    """Batched features (one preprocessor call, windows of different lengths) == per-stream."""
    pre, audio, _ = setup
    fz = StreamingFeaturizer(pre, CFG, device="cpu")
    # Streams start at different offsets and get different packet sizes, so their windows differ.
    starts, packets = [0, 1234, 5000, 160 * 37], [2560, 1000, 2560, 333]
    solo_sts = [fz.new_state() for _ in starts]
    batch_sts = [fz.new_state() for _ in starts]
    solo = [[] for _ in starts]
    batch = [[] for _ in starts]
    for r in range(40):
        items = []
        for k, (s0, p) in enumerate(zip(starts, packets)):
            chunk = audio[s0 + r * p: s0 + (r + 1) * p]
            solo[k].append(fz.push(solo_sts[k], chunk))
            items.append((batch_sts[k], chunk))
        for k, frames in enumerate(fz.push_many(items)):
            batch[k].append(frames)
    for k in range(len(starts)):
        a, b = torch.cat(solo[k], dim=1), torch.cat(batch[k], dim=1)
        assert a.shape == b.shape and a.shape[1] > 0
        assert torch.allclose(a, b, atol=1e-5), (k, (a - b).abs().max())
