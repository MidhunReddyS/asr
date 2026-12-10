"""TTS adapters, picked by name with OPENVOX_TTS_BACKEND.

Add a model family: write `openvox/tts/<name>/adapter.py` with a class that implements
`openvox.tts.base.StreamingTTS` and has `from_settings(settings)`, then add it here.
Nothing outside `openvox/tts/` changes.
"""

from __future__ import annotations

import importlib

from openvox.tts.base import (Alignment, AudioChunk, StreamingTTS, SynthRequest, TtsInfo, Voice,  # noqa: F401
                              VoiceSettings)

# name -> "module:Class". Imported lazily: an adapter's heavy dependencies load only when chosen.
BACKENDS = {
    "kokoro": "openvox.tts.kokoro.adapter:KokoroTTS",
    # A model-free adapter (tones shaped like speech, exact alignment). For tests, protocol work and
    # load tests of the server itself without a GPU.
    "tone": "openvox.tts.tone:ToneTTS",
}


def load_tts(settings) -> StreamingTTS:
    """Build the adapter named by settings.tts_backend and load its model."""
    try:
        target = BACKENDS[settings.tts_backend]
    except KeyError:
        raise ValueError(f"unknown OPENVOX_TTS_BACKEND {settings.tts_backend!r}; "
                         f"available: {', '.join(sorted(BACKENDS))}") from None
    module, cls = target.split(":")
    return getattr(importlib.import_module(module), cls).from_settings(settings)
