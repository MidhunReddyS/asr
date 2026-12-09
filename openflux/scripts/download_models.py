"""Pre-fetch the models into the Hugging Face cache (HF_HOME, the /models volume in Docker).

    docker compose run --rm openflux python scripts/download_models.py

Fetches the STT model (OPENFLUX_ASR_MODEL, NeMo backend) and Smart Turn
(OPENFLUX_SMART_TURN_MODEL). Silero VAD ships inside its pip package. Optional: the server
downloads on first start anyway; running this first keeps the first start fast.
"""

from __future__ import annotations

import os
import sys

from huggingface_hub import snapshot_download

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from openflux.config import settings  # noqa: E402
from openflux.engine.smart_turn import resolve_model  # noqa: E402

name = settings.asr_model
if name.endswith(".nemo"):
    print(f"skip local file {name}")
elif settings.stt_backend == "nemo":
    print(f"{name} -> {snapshot_download(repo_id=name, allow_patterns=['*.nemo', '*.json', '*.md'])}")
else:
    print(f"backend {settings.stt_backend}: its adapter downloads {name} on first load")

if settings.smart_turn:
    print(f"{settings.smart_turn_model} -> {resolve_model(settings.smart_turn_model)}")
