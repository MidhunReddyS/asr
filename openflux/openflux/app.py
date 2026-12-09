"""FastAPI entry point. Phase 0: health/readiness + model loading; /v2/listen lands in Phase 3."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from openflux.config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("openflux")


class _State:
    models = None  # openflux.engine.models.LoadedModels once loaded
    load_error: Optional[str] = None


state = _State()


async def _load_models() -> None:
    # Imported lazily so the API (and its tests) can run without torch/NeMo installed.
    from openflux.engine.models import load_all

    try:
        state.models = await asyncio.to_thread(
            load_all, settings.asr_model, settings.eou_model, settings.device, list(settings.asr_att_context)
        )
        log.info("Models ready on %s", state.models.device)
    except Exception as e:  # noqa: BLE001 - surface any load failure through /ready
        state.load_error = f"{type(e).__name__}: {e}"
        log.exception("Model loading failed")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load in the background so /health answers (and the container stays "alive") during the
    # multi-minute first download; /ready flips to 200 when done.
    task = asyncio.create_task(_load_models()) if settings.load_models else None
    yield
    if task and not task.done():
        task.cancel()


app = FastAPI(title="OpenFlux", version="0.0.1", lifespan=lifespan)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.get("/ready")
async def ready() -> JSONResponse:
    m = state.models
    body = {
        "ready": m is not None,
        "device": m.device if m else None,
        "asr_model": settings.asr_model,
        "eou_model": settings.eou_model,
        "error": state.load_error,
    }
    if m is not None:
        body["asr"] = m.asr_info.as_dict()
        body["eou"] = m.eou_info.as_dict()
    return JSONResponse(body, status_code=200 if m is not None else 503)
