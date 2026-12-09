# OpenFlux — build plan

A self-hosted, Flux-style streaming speech-to-text service: audio in over a WebSocket,
**turn-aware** transcript events out (`StartOfTurn`, `Update`, `EagerEndOfTurn`,
`TurnResumed`, `EndOfTurn`), running open NVIDIA models on our own GPU via Docker.

The old code in `../` (server.py, asr_service.py, nemo_utils.py) is the reference for
NeMo cache-aware streaming. We reuse its ideas, not its structure.

---

## 1. Target architecture

```
 client ──ws──▶  Gateway (FastAPI)  ──▶  Session (per connection)
                  auth, params,           audio ring buffer, StreamState x2,
                  protocol encode         TurnManager, outgoing event queue
                                               │  ready 80 ms chunks
                                               ▼
                                   Scheduler (one per GPU, own thread)
                                   collects chunks from all sessions each tick,
                                   batches them, runs both models, scatters results
                                     ├─ ASR model:  nemotron-speech-streaming-en-0.6b
                                     └─ EOU model:  parakeet_realtime_eou_120m-v1
```

Two models over the same 80 ms audio chunks:

| Model | Job | Why |
|---|---|---|
| `nvidia/nemotron-speech-streaming-en-0.6b` | The transcript (words, punctuation) | 600M cache-aware FastConformer-RNNT: much better accuracy than the 120M model |
| `nvidia/parakeet_realtime_eou_120m-v1` | End-of-turn probability | Trained to emit `<EOU>`; small, so it adds little cost |

Key rule: **the model holds no per-stream state.** Every stream has a `StreamState`
(encoder caches, feature buffer, previous decoder output). The scheduler stacks
states along the batch dimension for each step. This fixes the biggest bug in the
reference code: one global state shared by every connection.

### Phase 0 findings (2026-12-09, `tools/inspect_models.py`, test clip `tests/data/two_turns.wav`)

Measured on the dev laptop (GTX 1050 Ti 4 GB, torch 2.6 cu124, **NeMo 2.5.0**). Both models load and stream on NeMo 2.5.0. The model card's "NeMo 25.11 / install from main" is not required.

| | Nemotron 0.6b | Parakeet EOU 120m |
|---|---|---|
| Class / decoder | EncDecRNNTBPEModel, RNNT | EncDecRNNTBPEModel, RNNT |
| Parameters | 618M | 115M |
| Special tokens | `<unk>` only: **no `<EOU>`** → the two-model design is needed | `<EOU>`, `<EOB>`, `<unk>` |
| Lookahead options (`att_context_size`) | [70,0] 80 ms · [70,1] 160 ms · [70,6] 560 ms · [70,13] 1120 ms (default) | [70,1] 160 ms only |
| Encoder cache per stream | 7.7 MB (24 layers × 70 × 1024) | 2.7 MB (17 layers × 70 × 512) |
| GPU peak memory, 1 stream (fp32) | ~2.5 GB | ~0.5 GB |
| Output | Punctuation and capitals | lowercase, no punctuation |
| Test clip | Both sentences correct at every lookahead (80/160 ms lose the final "?") | Only the 1st sentence + `<EOU>`, then **silent** |

What this changes in the design:
1. **The EOU model must reset its state after every `<EOU>`.** Without a reset it outputs nothing more, in both streaming and offline mode. So it runs per turn: reset at EndOfTurn. Nemotron keeps its context across turns.
2. **Chunk size:** the EOU model only works at 160 ms. Run Nemotron at [70,1] (160 ms) too, so both models take the same chunk on every tick. This is now `OPENFLUX_ASR_ATT_CONTEXT` (default `70,1`).
3. **Memory is not the limit:** caches are about 10 MB per stream for both models, so 100 streams ≈ 1 GB. Capacity is limited by compute, so Phase 4 batching matters most.
4. **Laptop speed, one stream at 160 ms chunks:** Nemotron takes ~230 ms per step with torch 2.6 (venv), slower than real time, but **~117 ms in the Docker image (torch 2.8)**, so it just keeps up. The EOU model takes ~94 ms. Running both on one stream on the laptop is still over budget, so **measure real latency and capacity on the RTX 5070 server** (cu128 image).
6. Docker: pyarrow 26 needs NumPy 2 and broke the NeMo import. Pinned `pyarrow<26`.
5. Pinned `nemo_toolkit[asr]==2.5.0`. Re-run `tools/inspect_models.py` before upgrading.

---

## 2. Wire protocol (Flux-style)

`GET ws://host:8000/v2/listen?<params>` with header `Authorization: Token <key>`

| Query param | Default | Meaning |
|---|---|---|
| `encoding` | `linear16` | `linear16` or `mulaw` |
| `sample_rate` | `16000` | Input rate. Anything other than 16 kHz is resampled on the server |
| `eot_threshold` | `0.7` | End-of-turn confidence needed for `EndOfTurn` (0.5–0.9) |
| `eager_eot_threshold` | unset | Turns on `EagerEndOfTurn` / `TurnResumed`. Must be ≤ `eot_threshold` |
| `eot_timeout_ms` | `5000` | Force `EndOfTurn` after this much time without new words |

**Client → server:** binary audio frames (any size), plus JSON control messages:
`{"type":"CloseStream"}` (flush, send the final events, close) and
`{"type":"ForceEndOfTurn"}`.

**Server → client:**
```jsonc
{"type":"Connected","request_id":"…","sequence_id":0}
{"type":"TurnInfo","event":"Update","turn_index":0,
 "audio_window_start":0.0,"audio_window_end":1.84,
 "transcript":"what's the weather","words":[{"word":"what's","confidence":0.97}, …],
 "end_of_turn_confidence":0.12,"request_id":"…","sequence_id":7}
{"type":"Error","code":"BAD_PARAM","description":"…"}
```
`transcript` always holds the **full text of the current turn** (not only the newest piece).
We follow Flux's event names so existing Flux client code ports easily. Check field
names against Deepgram's docs before claiming compatibility.

### Turn state machine (per session)
```
IDLE ──first non-blank token──▶ IN_TURN            emit StartOfTurn
IN_TURN: transcript changed / every 240 ms         emit Update
IN_TURN: p_eot ≥ eager_eot_threshold (once)        emit EagerEndOfTurn → EAGER
EAGER:   new words, or p_eot < eager − 0.1         emit TurnResumed   → IN_TURN
IN_TURN|EAGER: p_eot ≥ eot_threshold
            or EOU model emitted <EOU>
            or no new words for eot_timeout_ms     emit EndOfTurn, turn_index++ → IDLE
```
`p_eot` = probability of the `<EOU>` token, computed from the EOU model's joint scores
on **every** frame (blank frames included). Smooth it over the last ~3 frames, then
calibrate it on real data (Phase 6).

---

## 3. Phases

Each phase ends with something that runs and a test that proves it.

### Phase 0 — Foundations
- [x] Project skeleton, `config.py` (settings from env vars), `protocol.py` (event models)
- [x] `.gitignore`, `.dockerignore`. (Separately: untrack `../venv` and `../__pycache__` from the parent repo.)
- [x] Dockerfile: torch CUDA build chosen by build arg (`TORCH_CUDA=cu128` default, `cu126` for Pascal), NeMo pinned. Models are **not** in the image: they download into the `/models` volume (`scripts/download_models.py` pre-fetches them)
- [x] `/health` (process up) and `/ready` (both models loaded and warmed up; 503 with the error otherwise). `engine/models.py` handles loading, inspection and warm-up
- [x] Spike: `tools/inspect_models.py`. Findings are in section 1
- [x] Docker image verified on the laptop GPU (`TORCH_CUDA=cu126`): `/ready` = 200 with both models, and streaming inside the container matches the local run
- [ ] `docker compose up` verified on the GPU server (cu128 image, RTX 5070)

**Done when:** `docker compose up` gives `/ready` = 200 on the GPU box.

### Phase 1 — Stateless streaming engine (single stream)
- [ ] `engine/features.py`: port `CacheFeatureBufferer`, state split into a per-stream object
- [ ] `engine/model_runner.py`: `ModelRunner(model).step(states: list[StreamState], chunks) -> list[StepResult]`. Works for a batch of 1 first
- [ ] `engine/state.py`: `StreamState` (cache_last_channel, cache_last_time, cache_len, feature buffer, previous hypothesis, emitted tokens)
- [ ] Turn handling: **do not** reset the Nemotron cache at EOU (keep its context). Track a token offset per turn instead. The EOU model **must** reset after `<EOU>`, otherwise it goes silent (Phase 0 finding)
- [ ] `tools/stream_wav.py`: feed a WAV through the engine in real time, print the tokens

**Done when:** the streaming transcript of a LibriSpeech sample is within ~1% WER of the same model's offline `transcribe()`.

### Phase 2 — Many sessions, correct
- [ ] `session.py`: one `Session` per WebSocket (audio buffer, 2× StreamState, outgoing queue)
- [ ] `scheduler.py`: **one** inference thread owns the GPU. Sessions submit chunks through a queue, so no two threads touch the model
- [ ] Backpressure: cap queued audio per session. Close a session that falls too far behind, with an `Error` message
- [ ] `max_sessions` limit: reject new connections cleanly when full

**Done when:** 5 clients stream 5 different WAVs at once and each transcript matches its single-stream run.

### Phase 3 — Turn detection and protocol
- [ ] `/v2/listen` endpoint: check query params, `Connected` message, binary/JSON frames, `CloseStream` flushes the last partial chunk (pad with silence)
- [ ] Per-frame `p_eot` from the EOU model's joint scores
- [ ] `turn.py`: the TurnManager state machine above. Pure Python, no torch, fully unit-tested
- [ ] Word confidences (average token probability per word) and `audio_window_start/end`
- [ ] Port the demo client to the new protocol and an AudioWorklet (ScriptProcessor is deprecated)

**Done when:** unit tests cover every state change. A 3-utterance WAV with pauses produces exactly 3 `EndOfTurn`s with the right text.

### Phase 4 — Batched GPU scheduler (throughput)
- [ ] Each tick (≈ every 80 ms, or sooner when the batch is full), take every session that has a chunk ready
- [ ] Stack the caches along the batch dimension, run the feature extractor, encoder step and batched greedy RNNT on both models, then split the results back out
- [ ] Mixed precision (bf16/fp16), `torch.inference_mode`, keep tensors on the GPU
- [ ] Later option: CUDA graphs for fixed batch sizes
- [ ] `bench/load_test.py`: N simulated real-time clients. Report p50/p95 step latency, end-of-turn latency and GPU use

**Done when:** a documented max number of streams per GPU at p95 step time < 80 ms (real time).

### Phase 5 — Production hardening
- [ ] API keys (hashed, from env var or file) and per-key concurrency limits
- [ ] Prometheus `/metrics`: active streams, step latency, queue depth, real-time factor, error counts
- [ ] Structured JSON logs with `request_id`. Graceful shutdown: stop accepting connections, let live sessions finish
- [ ] `mulaw` 8 kHz telephony input and resampling
- [ ] TLS through a reverse proxy (Caddy/nginx) in a second compose file. WebSocket timeouts tuned

### Phase 6 — Evaluation and SDK
- [ ] Eval harness: WER, end-of-turn latency (end of speech → `EndOfTurn`), false cutoffs (EndOfTurn in the middle of a sentence)
- [ ] Calibrate the `p_eot` smoothing and default thresholds on conversational data
- [ ] Optional: run the same audio through Deepgram Flux and compare side by side
- [ ] A small Python client SDK plus an example voice-agent loop (e.g. a Pipecat transport)

### Phase 7 — Later
- Multilingual: `nvidia/nemotron-3.5-asr-streaming-0.6b` (language-ID prompt)
- TensorRT / ONNX export for more streams per GPU
- Several GPUs: one scheduler per GPU, and a load balancer that keeps each WebSocket on one GPU
- Custom vocabulary / keyword boosting

---

## 4. Target layout

```
openflux/
  PLAN.md  README.md  requirements.txt  Dockerfile  docker-compose.yml  .env.example
  openflux/
    config.py          settings (env)                        [P0]
    protocol.py        wire event models                     [P0]
    app.py             FastAPI app, /health /ready /v2/listen [P0→P3]
    session.py         per-connection session                [P2]
    scheduler.py       GPU inference loop + batching         [P2→P4]
    turn.py            TurnManager state machine             [P3]
    audio.py           decoding, resampling, mulaw           [P3/P5]
    engine/
      state.py  features.py  model_runner.py  models.py      [P1]
  scripts/download_models.py                                 [P0]
  tools/stream_wav.py                                        [P1]
  bench/load_test.py                                         [P4]
  client/  (browser demo, AudioWorklet)                      [P3]
  tests/   unit (turn, protocol, audio) + e2e (needs GPU)
```
