import numpy as np
import pytest

from openflux.audio import AudioDecoder


def tone(rate, secs=1.0, freq=440.0):
    t = np.arange(int(rate * secs)) / rate
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_linear16_passthrough_with_split_samples():
    x = (np.arange(-500, 500, dtype=np.int16) * 30).astype("<i2")
    data = x.tobytes()
    dec = AudioDecoder("linear16", 16000)
    out = np.concatenate([dec.decode(data[i:i + 7]) for i in range(0, len(data), 7)])  # odd sizes
    np.testing.assert_array_equal(out, x.astype(np.float32) / 32768.0)


def test_mulaw_known_values():
    dec = AudioDecoder("mulaw", 16000)
    out = dec.decode(bytes([0xFF, 0x7F, 0x00, 0x80]))
    # 0xFF/0x7F are +/-0, 0x00/0x80 are the extremes (-/+ 32124)
    np.testing.assert_allclose(out * 32768, [0, 0, -32124, 32124])


@pytest.mark.parametrize("rate", [8000, 44100, 48000])
def test_streaming_resample_matches_one_shot(rate):
    pytest.importorskip("soxr")
    x = tone(rate)
    pcm = (x * 32767).astype("<i2").tobytes()
    dec = AudioDecoder("linear16", rate)
    parts = [dec.decode(pcm[i:i + 641]) for i in range(0, len(pcm), 641)]
    out = np.concatenate(parts + [dec.flush()])
    assert abs(len(out) - 16000) <= 2
    ref = tone(16000)
    n = min(len(out), len(ref)) - 200
    # same 440 Hz tone after resampling, no boundary glitches
    assert np.max(np.abs(out[100:n] - ref[100:n])) < 0.01


def test_mulaw_8k_telephony_roundtrip():
    pytest.importorskip("soxr")
    x = tone(8000)
    # encode with the standard mu-law formula, decode with the table
    mu = 255
    y = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    codes = (((y + 1) / 2 * 255).round()).astype(np.uint8)
    dec = AudioDecoder("mulaw", 8000)
    out = np.concatenate([dec.decode(codes.tobytes()), dec.flush()])
    assert abs(len(out) - 16000) <= 2


def test_unsupported_encoding():
    with pytest.raises(ValueError):
        AudioDecoder("opus", 16000)
