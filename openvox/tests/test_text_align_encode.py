import numpy as np
import pytest

from openvox import align
from openvox.encode import AudioEncoder, FormatError, alaw_encode, parse_format, to_int16, ulaw_encode
from openvox.text import TextBuffer, segment_text


# ---- text buffering ---------------------------------------------------------------------------------
def feed(buf: TextBuffer, text: str, step: int = 3) -> list[str]:
    out = []
    for i in range(0, len(text), step):  # like LLM tokens
        out += buf.add(text[i:i + step])
    return out


def test_auto_mode_one_segment_per_sentence():
    b = TextBuffer(auto_mode=True)
    out = feed(b, "Hello there. Dr. Smith is in room 3.5 today! How are you")
    assert out == ["Hello there. ", "Dr. Smith is in room 3.5 today! "]
    assert b.flush() == ["How are you "]


def test_auto_mode_message_ending_a_sentence_completes_it():
    b = TextBuffer(auto_mode=True)
    assert b.add("Sure thing.") == ["Sure thing. "]
    assert b.add("Mr.") == []  # an abbreviation doesn't end a sentence
    assert b.add(" Jones will call?") == ["Mr. Jones will call? "]


def test_schedule_mode_cuts_at_boundaries():
    b = TextBuffer(auto_mode=False, schedule=[20, 40])
    out = feed(b, "This is a short one, and then some more words follow here. And the rest of it goes on and on.")
    assert out[0] == "This is a short one, "  # clause boundary below 20 chars... at most 21 with the comma
    assert all(len(s.strip()) <= 41 for s in out)
    rest = b.flush()
    joined = "".join(out + rest)
    assert " ".join(joined.split()) == "This is a short one, and then some more words follow here. And the rest of it goes on and on."


def test_flush_and_try_trigger():
    b = TextBuffer()
    assert b.add("short ") == []
    assert b.try_trigger() == []
    assert b.flush() == ["short "]
    assert b.flush() == []
    assert segment_text("  a   b \n") == "a b "


# ---- alignment ----------------------------------------------------------------------------------------
def test_estimate_covers_chunk_and_is_monotonic():
    a = align.estimate("Hello, world. ", 2.0, 0.1, 1.6, word_weights=[4, 4])
    assert a.chars == list("Hello, world. ")
    assert a.starts[0] == pytest.approx(0.1)
    assert a.starts == sorted(a.starts)
    assert a.starts[-1] + a.durations[-1] == pytest.approx(2.0)


def test_ws_alignment_has_no_drift():
    a = align.estimate("abc def ", 1.2346)
    w = align.to_ws(a)
    ends = [s + d for s, d in zip(w["charStartTimesMs"], w["charDurationsMs"])]
    assert ends[:-1] == w["charStartTimesMs"][1:]
    assert ends[-1] == 1235
    h = align.to_http(a, offset=10.0)
    assert h["character_start_times_seconds"][0] == 10.0


# ---- encoding -----------------------------------------------------------------------------------------
def _ulaw_decode(b: bytes) -> np.ndarray:
    u = ~np.frombuffer(b, dtype=np.uint8).astype(np.int32) & 0xFF
    sign, exp, mant = u & 0x80, (u >> 4) & 7, u & 0x0F
    mag = (((mant << 3) + 0x84) << exp) - 0x84
    return np.where(sign, -mag, mag)


def test_ulaw_roundtrip_is_close():
    x = to_int16(0.5 * np.sin(np.linspace(0, 20, 800)).astype(np.float32))
    y = _ulaw_decode(ulaw_encode(x))
    assert np.max(np.abs(y - x)) < 0.04 * 32768


def test_alaw_known_values():
    assert alaw_encode(np.array([0], dtype=np.int16)) == bytes([0xD5])
    assert alaw_encode(np.array([-1], dtype=np.int16)) == bytes([0x55])
    assert alaw_encode(np.array([32767], dtype=np.int16)) == bytes([0xAA])


def test_formats_and_resampling():
    assert parse_format("pcm_16000") == ("pcm", 16000, 0)
    assert parse_format("mp3_44100_128") == ("mp3", 44100, 128)
    for bad in ("pcm_12345", "ulaw_16000", "wav", "mp3_44100_7"):
        with pytest.raises(FormatError):
            parse_format(bad)
    enc = AudioEncoder("pcm_16000", 24000)
    x = np.zeros(24000, dtype=np.float32)
    n = len(enc.encode(x[:12000])) + len(enc.encode(x[12000:])) + len(enc.flush())
    assert abs(n // 2 - 16000) <= 2
    mp3 = AudioEncoder("mp3_44100_128", 24000)
    data = mp3.encode(x) + mp3.flush()
    assert data[:3] == b"ID3" or data[0] == 0xFF
