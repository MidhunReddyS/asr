# OpenFlux

Self-hosted, Flux-style turn-aware streaming speech-to-text on open NVIDIA models
(Nemotron Speech Streaming for the transcript, Parakeet realtime EOU for end of turn).

**Status:** Phase 0 done (models load and are served behind `/ready`). Phase 1 (streaming engine) is next. See [PLAN.md](PLAN.md) for the architecture, wire protocol and phases.

## Run (GPU server)

```bash
cp .env.example .env
docker compose up --build
curl localhost:8000/health
curl localhost:8000/ready      # 503 while models download/load (first start: several minutes), then 200
```

On older GPUs (GTX 10xx / Pascal) build with `TORCH_CUDA=cu126 docker compose up --build`.

Check a model on a WAV file (prints the model's streaming properties, then the streaming and offline transcripts):

```bash
docker compose exec openflux python tools/inspect_models.py --wav /path/in/container.wav
```

## Develop locally

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install fastapi pydantic pytest              # enough for the unit tests
pytest
```
