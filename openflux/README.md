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

### Multilingual

`nvidia/nemotron-3.5-asr-streaming-0.6b` (same family, 40 language-locales, punctuation, automatic
language detection) needs NeMo 3.0 (in the image) and its own lookahead setting:

```bash
OPENFLUX_ASR_MODEL=nvidia/nemotron-3.5-asr-streaming-0.6b
OPENFLUX_ASR_ATT_CONTEXT=56,1          # 160 ms steps; the model's options are listed in /ready
OPENFLUX_DEFAULT_LANGUAGE=             # empty/auto = detect; or pin one, e.g. hi-IN
```

Clients choose per connection with Flux's `language_hint` (`?language_hint=hi-IN`, or just `hi`; several
hints = auto-detect). `/ready` lists the codes under `stt.languages`, and each `TurnInfo` carries
`language` (pinned or detected). Check it on your GPU, streaming against NeMo's offline output:
`python tools/check_multilingual.py hindi.wav:hi-IN english.wav:en-US`.

Another model family = one new adapter: a class in `openflux/stt/<name>/adapter.py` implementing
`openflux.stt.base.StreamingSTT` (batched `ingest` / `step` returning text pieces with times, and
`eou=True` if the model has its own end-of-utterance signal), registered in `BACKENDS`. Turn detection,
the scheduler and the API work with any adapter unchanged (16 kHz input for the VAD).

## Boost names and terms

List the words your users say that the model gets wrong (cities, names, products) and restart:

```bash
OPENFLUX_BOOST_PHRASES=Hyderabad,Chennai,flight      # and/or OPENFLUX_BOOST_FILE=/models/boost.txt
OPENFLUX_BOOST_ALPHA=1.0                             # strength; 0.5 = gentle
```

NeMo's GPU phrase boosting adds a bonus inside the decoder whenever the text so far is on the way to
one of the phrases, so a word is recognised right the first time (no correction step, no added delay).
It can only pull toward a phrase whose first piece the model already considered: "Hydro" became
"Hyderabad" and "slide" became "flight", but "Shenhai" stayed. One list for all connections.
`/ready` shows it under `stt.details.phrase_boosting`. Measured effect: PLAN.md, finding 14.

## How end of turn is decided

Silero VAD runs on every stream (batched, CPU). After 200 ms of silence, Smart Turn v3 judges the turn's
audio once (worker thread, ~80 ms) and its P(complete) arrives as its own event. End-of-turn confidence:
Smart Turn's P (halved if the turn ends in "and", "um", ...), raised by the model's own end-of-utterance
when both agree, then rising to 1.0 over 3 s of silence as the fallback. A model end-of-utterance alone only
reaches the eager range. Details and the measured trade-offs: PLAN.md, Phase 5.

A turn **starts** (`StartOfTurn`, which a voice agent uses to stop talking when the user barges in) once
a VAD has heard 200 ms of continuous speech (`OPENFLUX_TURN_START_MS`; 0 = wait for the first word, which
the STT emits ~0.8 s after it is said). That VAD is Pipecat's own Silero model (shipped in the image,
`OPENFLUX_START_VAD_MODEL`): it ignores mouse clicks and short noises that the Silero 6 used for pauses
calls speech. A turn that gets no words (a cough) ends with an empty `EndOfTurn`, trigger `no_words`.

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
# Turn taking, live against a running server (PLAN.md, Phase 7):
python bench/make_turn_set.py --out bench/turnset   # labelled set (Kokoro TTS; a Pipecat venv has it)
python bench/turn_eval.py bench/turnset --eot 0.7 -v   # end-of-turn latency, false cutoffs, WER
python tools/pipecat_flux_check.py tests/data/two_turns.wav --eager   # through Pipecat's Flux service
# against a running server: N real-time clients on /v2/listen, ascending, stops when it falls behind
python bench/load_test.py --url ws://localhost:8000 --clients 1,8,16,24,32 --duration 30
# server with OPENFLUX_DEBUG_ENDPOINTS=1, then:
python tools/ws_client.py a.wav b.wav c.wav d.wav e.wav --concurrency-check
```

## Access, logs and restarts

- **API keys**: set `OPENFLUX_API_KEYS` or `OPENFLUX_API_KEYS_FILE` (only SHA-256 hashes are stored).
  Make one with `docker compose exec openflux python scripts/new_api_key.py <name> [max_streams]`; it prints
  the key for the client and the line for the keys file. Clients send `Authorization: Token <key>` (or
  `Bearer`); browsers use the WebSocket subprotocol `["token", "<key>"]` (the demo page has a key field).
  No or a wrong key: the handshake is refused (HTTP 403). A key at its own stream limit:
  `TOO_MANY_STREAMS`. `/stats` and `/debug/stream` need a key too; `/health` and `/ready` don't.
- **Logs**: one JSON object per line (`OPENFLUX_LOG_FORMAT=text` for reading by eye). Every line from
  a session carries its `request_id` (the one the client sees), and each session ends with a
  `session ended` line: key, reason, duration, seconds of audio, turns.
- **Restarts don't cut people off**: on SIGTERM the server refuses new sessions (`SHUTTING_DOWN`,
  `/ready` 503), tells live ones (`Warning SERVER_SHUTTING_DOWN`) and lets them finish for up to
  `OPENFLUX_SHUTDOWN_GRACE_SECONDS` (30); a second signal stops at once.
- **Idle sessions** are closed after `OPENFLUX_IDLE_TIMEOUT_SECONDS` (30) without audio; send
  `{"type": "KeepAlive"}` to keep a quiet connection open.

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
- **Pipecat**: OpenFlux is a drop-in for Pipecat's `DeepgramFluxSTTService`; point its `url` at the server:

  ```python
  stt = DeepgramFluxSTTService(api_key=os.getenv("OPENFLUX_API_KEY") or "none",
                               url="ws://<server>:8000/v2/listen")
  ```

  Turn start/end, interim and final transcripts, eager end of turn, `Configure` and Pipecat's STT usage
  metrics all work unchanged (`keyterm` is ignored with a warning; use `OPENFLUX_BOOST_PHRASES`).
  `tools/pipecat_flux_check.py` (run with a Pipecat project's Python) streams a WAV through the real
  service and reports every turn, as a bot would see it.
