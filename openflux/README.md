# OpenFlux

Self-hosted, Flux-style turn-aware streaming speech-to-text on open NVIDIA models
(Nemotron Speech Streaming for the transcript, Parakeet realtime EOU for end of turn).

**Status:** Phases 0–4 are done. `/v2/listen` is Flux-compatible and sends turn events, with eager mode, mulaw input and resampling, and a browser demo at `/` with live latency and load metrics. The scheduler batches all streams into one GPU step per model, with batched features and CUDA-graph encoders: **32 simultaneous real-time streams** verified on an RTX 5070 Ti laptop (round p95 64 ms against a 160 ms budget, word lag 100 ms p50). Next: Phase 5 (production hardening).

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
pip install fastapi pydantic pytest numpy soxr httpx   # enough for the unit tests
pytest
```

## Tests

```bash
pytest                                          # fast tests (no models needed)
OPENFLUX_MODEL_TESTS=1 pytest                   # + end-to-end engine tests (GPU + models, slow)
python tools/stream_wav.py tests/data/two_turns.wav --trace   # watch turns being detected
python tools/eval_parity.py                     # streaming vs offline WER on 73 LibriSpeech clips
python tools/listen.py tests/data/three_turns.wav --eot-threshold 0.9 --eager 0.6 --expect-turns 3
python bench/batch_bench.py --check 16        # batched output == one stream at a time?
python bench/batch_bench.py --sweep 1,4,8,16  # round time per batch size (guarded; stop other GPU work first)
python bench/profile_step.py --streams 8 --split   # time per stage (encoders, decoding, features)
# against a running server: N real-time clients on /v2/listen, ascending, stops when it falls behind
python bench/load_test.py --url ws://localhost:8000 --clients 1,8,16,24,32 --duration 30
# server with OPENFLUX_DEBUG_ENDPOINTS=1, then:
python tools/ws_client.py a.wav b.wav c.wav d.wav e.wav --concurrency-check
```

## Use it

- Browser demo: open `http://<server>:8000/` and press **Start microphone**. Browsers only allow the
  microphone on `localhost` or HTTPS.
- Live metrics: the demo page shows this connection's latency and the server's load. The same numbers are
  at `GET /stats` (JSON).
- Capacity settings (`.env`): `OPENFLUX_MAX_SESSIONS` (default 32) caps open streams, extra connections get
  `AT_CAPACITY`; `OPENFLUX_MAX_BATCH` (default 64) caps one GPU batch; `OPENFLUX_CUDA_GRAPHS` (default 1).
  Restart the container after changing them (`docker compose up -d`).
- API: `ws://<server>:8000/v2/listen?encoding=linear16&sample_rate=16000&eot_threshold=0.9`. It uses
  Deepgram Flux's message shapes (`Connected`, `TurnInfo` with `StartOfTurn` / `Update` / `EagerEndOfTurn` /
  `TurnResumed` / `EndOfTurn`). See PLAN.md section 2.
