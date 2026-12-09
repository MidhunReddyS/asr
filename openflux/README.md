# OpenFlux

Self-hosted, Flux-style turn-aware streaming speech-to-text on open models: any streaming STT model
behind one adapter interface (default: NVIDIA Nemotron Speech Streaming), with end of turn from
Silero VAD + Smart Turn v3, plus the STT model's own end-of-utterance signal when it has one.

**Status:** Phases 0–5 are done. `/v2/listen` is Flux-compatible and sends turn events, with eager mode, mulaw input and resampling, and a browser demo at `/` with live latency and load metrics. The scheduler batches all streams into one GPU step, with batched features and CUDA-graph encoders: **32 simultaneous real-time streams** verified on an RTX 5070 Ti laptop (Phase 4). Phase 5 made the STT model swappable from `.env` and replaced the second (EOU) model with Silero VAD + Smart Turn: a clear end of turn is now detected **0.25–0.55 s after the last word** (was ~1.2 s), and 32 real-time streams run at 50 ms round p95 (was 64 ms). Next: Phase 6 (production hardening).

## Run (GPU server)

```bash
cp .env.example .env
docker compose up --build
curl localhost:8000/health
curl localhost:8000/ready      # 503 while models download/load (first start: several minutes), then 200
```

On older GPUs (GTX 10xx / Pascal) build with `TORCH_CUDA=cu126 docker compose up --build`.

Check a NeMo model on a WAV file (prints the model's streaming properties, then the streaming and offline transcripts):

```bash
docker compose exec openflux python tools/inspect_models.py --wav /path/in/container.wav
```

## Swap the STT model

Set it in `.env` and restart (`docker compose up -d`); nothing else changes. The new model is downloaded
into the `models` volume on its first start (`/ready` returns 503 until it is loaded), then starts in ~17 s.

```bash
OPENFLUX_STT_BACKEND=nemo                                   # adapter: openflux/stt/__init__.py
OPENFLUX_ASR_MODEL=nvidia/parakeet_realtime_eou_120m-v1     # any NeMo cache-aware streaming RNNT model
```

Another model family = one new adapter: a class in `openflux/stt/<name>/adapter.py` implementing
`openflux.stt.base.StreamingSTT` (batched `ingest` / `step` returning text pieces with times, and
`eou=True` if the model has its own end-of-utterance signal), registered in `BACKENDS`. Turn detection,
the scheduler and the API work with any adapter unchanged (16 kHz input for the VAD).

## How end of turn is decided

Silero VAD runs on every stream (batched, CPU). After 200 ms of silence, Smart Turn v3 judges the turn's
audio once (worker thread, ~80 ms) and its P(complete) arrives as its own event. End-of-turn confidence:
Smart Turn's P (halved if the turn ends in "and", "um", ...), raised by the model's own end-of-utterance
when both agree, then rising to 1.0 over 3 s of silence as the fallback. A model end-of-utterance alone only
reaches the eager range. Details and the measured trade-offs: PLAN.md, Phase 5.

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
python tools/stream_wav.py tests/data/three_turns.wav --eager 0.5 --trace   # watch turns being detected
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
