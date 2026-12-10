"""STT adapters, picked by name with OPENFLUX_STT_BACKEND (Phase 5).

Add a model family: write `openflux/stt/<name>/adapter.py` with a class that implements
`openflux.stt.base.StreamingSTT` and has `from_settings(settings)`, then add it here.
Nothing outside `openflux/stt/` changes.
"""

from __future__ import annotations

import importlib

from openflux.stt.base import Piece, StreamingSTT, SttInfo, SttUpdate, join_pieces, pieces_text, resolve_language  # noqa: F401

# name -> "module:Class". Imported lazily: an adapter's heavy dependencies (torch, NeMo, ...)
# load only when that adapter is chosen.
BACKENDS = {
    "nemo": "openflux.stt.nemo.adapter:NemoStreamingSTT",
}


def load_stt(settings) -> StreamingSTT:
    """Build the adapter named by settings.stt_backend and load its model."""
    try:
        target = BACKENDS[settings.stt_backend]
    except KeyError:
        raise ValueError(f"unknown OPENFLUX_STT_BACKEND {settings.stt_backend!r}; "
                         f"available: {', '.join(sorted(BACKENDS))}") from None
    module, cls = target.split(":")
    return getattr(importlib.import_module(module), cls).from_settings(settings)
