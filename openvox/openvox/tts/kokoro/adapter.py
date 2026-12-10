"""Kokoro-82M (Apache-2.0) through kokoro-onnx: ONNX Runtime on CPU or GPU, 24 kHz, ~50 voices.

    OPENVOX_TTS_BACKEND=kokoro
    OPENVOX_KOKORO_MODEL=/models/kokoro/kokoro-v1.0.onnx     (downloaded on first start if missing)
    OPENVOX_KOKORO_VOICES=/models/kokoro/voices-v1.0.bin
    OPENVOX_DEVICE=cuda|cpu                                  (cuda needs onnxruntime-gpu)

Kokoro renders a whole sentence at once (non-autoregressive), so a request is split into sentences
and one chunk is yielded per sentence: the first sentence's audio goes out while the next renders.
This ONNX export reports no durations, so character times are estimated (openvox.align.estimate,
weighted by each word's phoneme count, inside the sentence's measured speech region).
"""

from __future__ import annotations

import logging
import os
import threading
import time
import urllib.request
from typing import Iterator, Optional

import numpy as np

from openvox import align
from openvox.text import _CLAUSE_END, _sentence_cuts
from openvox.tts.base import AudioChunk, SynthRequest, TtsInfo, Voice

log = logging.getLogger(__name__)

RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
SAMPLE_RATE = 24000
MAX_PHONEMES = 500  # the model's context is 510 tokens
LEAD_S = 0.03  # silence kept before speech
TRAIL_SENTENCE_S = 0.25  # ... and after it: the pause between sentences
TRAIL_CLAUSE_S = 0.12

# voice name prefix -> (espeak language for kokoro-onnx, accent label)
_LANG = {"a": ("en-us", "american"), "b": ("en-gb", "british"), "e": ("es", "spanish"), "f": ("fr-fr", "french"),
         "h": ("hi", "hindi"), "i": ("it", "italian"), "p": ("pt-br", "brazilian")}
# j (Japanese) and z (Mandarin) voices need the misaki G2P, which kokoro-onnx's espeak path lacks.


def _download(url: str, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".part"
    log.info("downloading %s -> %s", url, path)
    t0 = time.monotonic()
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:  # noqa: S310 - fixed https URL
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    os.replace(tmp, path)
    log.info("downloaded %s (%.0f MB, %.0f s)", os.path.basename(path), os.path.getsize(path) / 2**20,
             time.monotonic() - t0)


class KokoroTTS:
    def __init__(self, model_path: str, voices_path: str, device: str = "cpu", threads: int = 0,
                 download: bool = True):
        import onnxruntime as ort
        from kokoro_onnx import Kokoro

        for p in (model_path, voices_path):
            if not os.path.exists(p):
                if not download:
                    raise FileNotFoundError(p)
                _download(RELEASE + os.path.basename(p), p)

        if device.startswith("cuda") and hasattr(ort, "preload_dlls"):
            try:  # onnxruntime-gpu[cuda,cudnn]: load the CUDA/cuDNN libraries that came as pip packages
                ort.preload_dlls()
            except Exception as e:  # noqa: BLE001 - system CUDA may still work
                log.warning("onnxruntime.preload_dlls() failed: %s", e)
        opts = ort.SessionOptions()
        if threads > 0:
            opts.intra_op_num_threads = threads
        # ORT's worker threads spin-wait between runs by default, keeping every core busy: that starved
        # the event loop (audio left the server seconds late on a laptop CPU). Sleep instead.
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
        available = ort.get_available_providers()
        if device.startswith("cuda") and "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            if device.startswith("cuda"):
                log.warning("OPENVOX_DEVICE=%s but ONNX Runtime has no CUDA provider (%s): running on CPU",
                            device, ", ".join(available))
            providers = ["CPUExecutionProvider"]
        sess = ort.InferenceSession(model_path, sess_options=opts, providers=providers)
        self.device = "cuda" if sess.get_providers()[0] == "CUDAExecutionProvider" else "cpu"
        self.kokoro = Kokoro.from_session(sess, voices_path)
        self._g2p_lock = threading.Lock()  # espeak (via phonemizer) is not thread-safe
        self._voices = []
        for name in sorted(self.kokoro.get_voices()):
            if name[:1] in _LANG:
                lang, accent = _LANG[name[0]]
                gender = {"f": "female", "m": "male"}.get(name[1:2], "")
                self._voices.append(Voice(name, name.split("_", 1)[-1].capitalize(), lang, gender, accent))
        langs = sorted({v.language for v in self._voices})
        self.info = TtsInfo(backend="kokoro", model="kokoro_82m", sample_rate=SAMPLE_RATE, languages=langs,
                            streaming="sentence", alignment="estimated",
                            details={"model_path": model_path, "device": self.device, "providers": sess.get_providers(),
                                     "voices": len(self._voices)})

    @classmethod
    def from_settings(cls, s) -> "KokoroTTS":
        return cls(s.kokoro_model, s.kokoro_voices, device=s.device, threads=s.onnx_threads,
                   download=s.download_models)

    def voices(self) -> list[Voice]:
        return list(self._voices)

    def describe(self) -> dict:
        return self.info.as_dict()

    def warm_up(self) -> None:
        v = self._voices[0]
        for _ in self.synthesize(SynthRequest("Hello there. ", v)):
            pass

    # ---- synthesis --------------------------------------------------------------------------------
    def _phonemize(self, text: str, lang: str) -> str:
        with self._g2p_lock:
            return self.kokoro.tokenizer.phonemize(text, lang)

    def _pieces(self, text: str, lang: str) -> list[tuple[str, str]]:
        """Split into sentences (then clauses, then words if still too long): (text, phonemes)."""
        out: list[tuple[str, str]] = []
        prev = 0
        for c in _sentence_cuts(text) + [len(text)]:
            while c < len(text) and text[c].isspace():  # the space after a sentence ends its piece
                c += 1
            piece = text[prev:c]
            if c <= prev:
                continue
            prev = c
            if not piece.strip():
                if out:  # whitespace only: keep it with the previous piece (alignment covers every character)
                    out[-1] = (out[-1][0] + piece, out[-1][1])
                continue
            out.extend(self._fit(piece, lang))
        return out

    def _fit(self, piece: str, lang: str) -> list[tuple[str, str]]:
        ph = self._phonemize(piece, lang)
        if len(ph) <= MAX_PHONEMES:
            return [(piece, ph)]
        cuts = [m.end() for m in _CLAUSE_END.finditer(piece)]
        if not cuts:  # no clause boundary: halve at a space
            mid = piece.rfind(" ", 0, len(piece) // 2 + 1)
            if mid <= 0:
                return [(piece, ph[:MAX_PHONEMES])]
            cuts = [mid + 1]
        best = min(cuts, key=lambda c: abs(c - len(piece) // 2))
        return self._fit(piece[:best], lang) + self._fit(piece[best:], lang)

    def synthesize(self, request: SynthRequest) -> Iterator[AudioChunk]:
        lang = request.language or request.voice.language
        style = self.kokoro.get_voice_style(request.voice.voice_id)
        speed = float(min(2.0, max(0.5, request.settings.speed or 1.0)))  # Kokoro's range
        for piece, phonemes in self._pieces(request.text, lang):
            if not phonemes.strip():  # nothing speakable (e.g. only symbols): keep the alignment whole
                pcm = np.zeros(int(0.05 * SAMPLE_RATE), dtype=np.float32)
                yield AudioChunk(pcm, align.estimate(piece, pcm.size / SAMPLE_RATE))
                continue
            audio, _ = self.kokoro._create_audio(phonemes, style, speed)
            pcm = self._trim(np.asarray(audio, dtype=np.float32).reshape(-1), piece)
            s0, s1 = align.speech_bounds(pcm, SAMPLE_RATE)
            total = pcm.size / SAMPLE_RATE
            yield AudioChunk(pcm, align.estimate(piece, total, s0, s1, self._word_weights(piece, phonemes)))

    @staticmethod
    def _trim(pcm: np.ndarray, piece: str) -> np.ndarray:
        """Kokoro starts every render with ~0.3 s of silence: keep 30 ms before the speech (audio starts
        sooner) and a natural pause after it (longer after a sentence than after a clause)."""
        s0, s1 = align.speech_bounds(pcm, SAMPLE_RATE)
        end = piece.rstrip()
        tail = TRAIL_SENTENCE_S if end[-1:] in ".!?…" else TRAIL_CLAUSE_S
        a = max(0, int((s0 - LEAD_S) * SAMPLE_RATE))
        b = min(pcm.size, int((s1 + tail) * SAMPLE_RATE))
        return pcm[a:b] if b > a else pcm

    @staticmethod
    def _word_weights(piece: str, phonemes: str) -> Optional[list[float]]:
        """Phonemes per word, when the phonemizer kept one phoneme word per text word."""
        pw = phonemes.split()
        tw = align.words(piece)
        if len(pw) != len(tw):
            return None
        return [float(sum(ch.isalpha() for ch in p) or 1) for p in pw]
