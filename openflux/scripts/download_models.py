"""Pre-fetch both models into the Hugging Face cache (HF_HOME, the /models volume in Docker).

    docker compose run --rm openflux python scripts/download_models.py

Optional: the server downloads on first start anyway. Running this first keeps the
first start fast and lets you check the download separately.
"""

from __future__ import annotations

import os
import sys

from huggingface_hub import snapshot_download

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from openflux.config import settings  # noqa: E402

for name in (settings.asr_model, settings.eou_model):
    if name.endswith(".nemo"):
        print(f"skip local file {name}")
        continue
    path = snapshot_download(repo_id=name, allow_patterns=["*.nemo", "*.json", "*.md"])
    print(f"{name} -> {path}")
