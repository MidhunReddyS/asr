# OpenFlux

Self-hosted, Flux-style turn-aware streaming speech-to-text on open NVIDIA models
(Nemotron Speech Streaming for the transcript, Parakeet realtime EOU for end of turn).

**Status:** Phase 3 is done. `/v2/listen` is Flux-compatible and sends turn events, with eager mode, mulaw input and resampling, and a browser demo at `/`. Phase 4 is in progress: the scheduler batches all streams into one GPU step per model (16 real-time streams verified on an RTX 5070 Ti laptop; the limit is higher and not yet measured). Next: the WebSocket load test, mixed precision, and the capacity number.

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
# server with OPENFLUX_DEBUG_ENDPOINTS=1, then:
python tools/ws_client.py a.wav b.wav c.wav d.wav e.wav --concurrency-check
```

## Use it

- Browser demo: open `http://<server>:8000/` and press **Start microphone**. Browsers only allow the
  microphone on `localhost` or HTTPS.
- API: `ws://<server>:8000/v2/listen?encoding=linear16&sample_rate=16000&eot_threshold=0.9`. It uses
  Deepgram Flux's message shapes (`Connected`, `TurnInfo` with `StartOfTurn` / `Update` / `EagerEndOfTurn` /
  `TurnResumed` / `EndOfTurn`). See PLAN.md section 2.
