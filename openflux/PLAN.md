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

## 2. Wire protocol (Flux-style): implemented in Phase 3

`ws://host:8000/v2/listen?<params>`. Message shapes follow Deepgram Flux's API reference
(checked 2026-12), so Flux client code can be ported by changing the URL. API-key auth comes in Phase 5.

| Query param | Default | Meaning |
|---|---|---|
| `encoding` | `linear16` | `linear16` or `mulaw` (anything else gives `Error BAD_REQUEST`) |
| `sample_rate` | `16000` | 8000–48000. Any rate other than 16 kHz is resampled on the server (soxr, streaming) |
| `eot_threshold` | `0.7` (`OPENFLUX_DEFAULT_EOT_THRESHOLD`) | 0.5–1.0. Confidence needed for a model-triggered `EndOfTurn`. 1.0 means only timeout/manual end a turn |
| `eager_eot_threshold` | unset | 0.3–0.9, ≤ `eot_threshold`. Turns on `EagerEndOfTurn` / `TurnResumed` |
| `eot_timeout_ms` | `5000` | 500–60000. `EndOfTurn` (trigger `timeout`) after this long without new words |
| `model` | `flux-general-en` | Accepted for compatibility; ignored |
| `keyterm`, `language_hint`, `redact`, `numerals`, `profanity_filter` | — | Not supported: the server sends `Warning UNSUPPORTED_PARAMETER` and ignores them |

**Client → server:** binary audio frames (any size) and JSON text frames:
- `{"type":"CloseStream"}`: flush, send the final events, then the server closes the socket.
- `{"type":"ForceEndTurn"}`: gives `EndOfTurn` with `trigger:"manual"`.
- `{"type":"Configure","thresholds":{…}}`: gives `ConfigureSuccess` / `ConfigureFailure`.
- Anything else gives `Warning UNKNOWN_MESSAGE`.

**Server → client** (`sequence_id` counts every message from 0):
```jsonc
{"type":"Connected","request_id":"…","sequence_id":0}
{"type":"TurnInfo","request_id":"…","sequence_id":7,"event":"EndOfTurn","turn_index":0,
 "audio_window_start":0.96,"audio_window_end":4.8,
 "transcript":"Hi, I need to change my flight to Boston",
 "words":[{"word":"Hi,","confidence":0.98,"start":0.96,"end":1.04}, …],
 "end_of_turn_confidence":0.92,"trigger":"model"}
{"type":"Error","sequence_id":0,"code":"BAD_REQUEST","description":"…"}
```
- Events: `StartOfTurn`, `Update` (about every 0.25 s of audio during a turn), `EagerEndOfTurn`, `TurnResumed`, `EndOfTurn`.
- `trigger` (EndOfTurn only): `model`, `timeout`, `manual`, plus `end_of_stream` when `CloseStream` ends an open turn.
- Error codes: `BAD_REQUEST`, `NOT_READY`, `AT_CAPACITY` (1013), `TOO_FAR_BEHIND`, `INTERNAL`.

### Turn state machine and confidence (`openflux/turn.py`)
```
IDLE ──first word──▶ IN_TURN                               StartOfTurn
IN_TURN: every ~0.25 s of audio                            Update
IN_TURN: conf ≥ eager_eot_threshold                        EagerEndOfTurn → EAGER
EAGER:   any new token                                     TurnResumed    → IN_TURN
IN_TURN|EAGER: conf ≥ eot_threshold (<1.0)                 EndOfTurn trigger=model
               no new words for eot_timeout_ms             EndOfTurn trigger=timeout
               ForceEndTurn / CloseStream                  EndOfTurn trigger=manual / end_of_stream
```
`end_of_turn_confidence` is built from **events**, because the raw `<EOU>` log-probability is not
calibrated (Phase 1 finding 4):
- When the EOU model emits `<EOU>`/`<EOB>` with no new words since, confidence becomes **0.6** (`OPENFLUX_EOU_CONFIDENCE`). It then rises linearly to 1.0 over **1.0 s** (`OPENFLUX_EOU_RAMP_SECONDS`) of continued silence.
- Before any `<EOU>`, silence alone raises it to at most 0.45 over 3 s. That can trigger eager mode but never `EndOfTurn`.
- Any new word resets it.

So `eot_threshold` acts as a **hold time after `<EOU>`**: 0.7 → +0.25 s, 0.8 → +0.5 s,
0.9 → +0.75 s. Fitting a properly calibrated score on conversational data is Phase 6.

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
- [x] `engine/features.py`: `StreamingFeaturizer` + per-stream `FeatureState`. **Exactly** matches NeMo's offline features (tested, any packet size). 16 ms lookahead, bounded buffer
- [x] `engine/model_runner.py`: `ModelRunner(model).step(states)` with per-stream `ModelStreamState` (caches, pending frames, pre-encode cache, decoder state). Batch of 1 per stream for now
- [x] `engine/stream.py`: `Engine` / `Stream` share one featurizer and run Nemotron and the EOU model in lockstep, 160 ms per `Tick`
- [x] Turn handling: Nemotron is never reset. Tokens move out of the hypothesis every step (only the decoder state stays). The EOU model resets after `<EOU>`/`<EOB>`, so both turns in the test clip are now detected
- [x] `tools/stream_wav.py` (turns + `--trace`), `tools/eval_parity.py` (LibriSpeech exit test)

**Done when:** the streaming transcript of a LibriSpeech sample is within ~1% WER of the same model's offline `transcribe()`.

**Result (2026-12-09):** 73 LibriSpeech dev-clean clips (481 s): offline 5.65% WER, streaming 5.65%. **Streaming = offline on 73/73 clips.**

#### Phase 1 findings
1. **The two models share features and step timing.** Their preprocessors are identical (128 mel, n_fft 512, no normalisation) and so are their streaming shapes at [70,1]: first step 9 frames, then 16 new + 9 cached frames, 2 encoder frames out. One featurizer per stream feeds both, and `Engine` checks this at startup.
2. **Memory leak avoided:** with `preserve_alignments`, NeMo keeps every frame's full-vocabulary scores and every token forever. The runner moves them out each step and keeps only `dec_state`. `tests/test_engine_e2e.py` checks the state stays flat.
3. **Bug found: `transcribe()` leaves dropout on.** NeMo's `transcribe()` "unfreezes" the encoder/decoder/joint when it finishes, which puts them in train mode. Streaming afterwards was random and wrong (14.5% WER, nondeterministic). `ModelRunner` now forces eval mode before every step, and there's a regression test. The server must never call `transcribe()` on the serving models anyway.
4. **`<EOU>` probability is not a usable confidence as is.** Its log-probability is about −950 during speech, about −200 in silence and just before `<EOU>`, and 0 at `<EOU>`. Phase 3 needs a calibrated score (e.g. temperature/affine on the logit margin, fitted in Phase 6) to drive `eot_threshold` / `eager_eot_threshold`. The `<EOU>` token itself is the reliable signal: it fired 0.8 s and 0.3 s after the last word of each turn in the test clip.
5. **Punctuation lands in the next turn:** Nemotron outputs a sentence's full stop together with the *next* word (`'. Actually'`). Phase 3's TurnManager should move leading punctuation back to the turn that just ended.
6. **Laptop speed:** 0.43× real time for both models on the GTX 1050 Ti (torch 2.6). It's only usable for correctness work; speed must be measured on the server.

### Phase 2 — Many sessions, correct
- [x] `session.py`: one `Session` per WebSocket. Turns linear16 bytes into samples (handles an int16 sample split across messages) and receives scheduler events thread-safely on an `asyncio.Queue`
- [x] `scheduler.py`: **one** thread owns the GPU. Each round: move every inbox's audio into its stream (features only), then give each stream that is ready **one** 160 ms step (round-robin, so a big backlog can't starve others). One failing stream gets an `INTERNAL` error; the others carry on
- [x] `Stream` API split into `ingest` / `ready` / `step` / `close_input`. Phase 4 batches the "one step per ready stream" part
- [x] Backpressure: a stream whose unprocessed audio exceeds `OPENFLUX_MAX_BACKLOG_SECONDS` (default 5) gets `TOO_FAR_BEHIND` and is closed
- [x] `OPENFLUX_MAX_SESSIONS` limit: a new connection over the limit gets `AT_CAPACITY` (close code 1013). A disconnect frees the slot immediately
- [x] `/debug/stream` (only with `OPENFLUX_DEBUG_ENDPOINTS=1`): raw per-step output with token ids. `/ready` reports stream stats. `tools/ws_client.py` with `--concurrency-check`
- [x] Tests: `tests/test_scheduler.py` and `tests/test_debug_ws.py` use a fake engine (`tests/fakes.py`), so the scheduling logic is tested without a GPU

**Done when:** 5 clients stream 5 different WAVs at once and each transcript matches its single-stream run.

**Result (2026-12-09):** `two_turns.wav` + 4 LibriSpeech clips (73 s total) over WebSockets: **all 5 concurrent streams gave token-for-token the same output as their single-stream runs**, with 0 errors and 0 dropped. The laptop managed 0.40× real time *in total* (mean 371 ms per step for both models), so on this GPU even one live stream falls behind. Capacity is a server question for Phase 4.

### Phase 3 — Turn detection and protocol
- [x] `/v2/listen` (`listen.py`): query validation, `Connected`, binary + JSON frames, `CloseStream` flush, `ForceEndTurn`, `Configure`, `Warning`s. Message shapes checked against Flux's API reference
- [x] End-of-turn confidence from `<EOU>` events plus silence (section 2). Each `Tick` keeps the raw per-frame `<EOU>` log-prob for Phase 6 calibration
- [x] `turn.py`: the TurnManager state machine. Pure Python; 13 unit tests cover every transition
- [x] Words with confidence (mean token probability) and `start`/`end`; `audio_window_start/end`. Nemotron emits the previous sentence's "." with the next word, so a turn's leading punctuation is dropped and its first letter is capitalised
- [x] `audio.py`: `mulaw` and any sample rate from 8 to 48 kHz, through soxr's streaming resampler (no clicks at packet boundaries)
- [x] Browser demo at `/` (`client/`):
  - AudioWorklet capture at the device's own rate
  - threshold settings, live turns, eager/resumed shown
  - event log and an "End turn now" button (ForceEndTurn)
- [x] `tools/listen.py`: streams a WAV to `/v2/listen`, prints the events, `--expect-turns N`
- [x] Fake-engine endpoint tests: `tests/test_listen.py` (13 tests)

**Done when:** unit tests cover every state change. A 3-utterance WAV with pauses produces exactly 3 `EndOfTurn`s with the right text.

**Result (2026-12-09):** `tests/data/three_turns.wav` has 3 utterances; the 2nd has a 0.7 s pause mid-sentence.
- `eot_threshold=0.9`: **exactly 3 EndOfTurns, all with correct text**, each 0.8–1.1 s after the last word. The result is the same at 8 kHz (server-side resampling) and from the browser demo (48 kHz AudioWorklet).
- With `eager_eot_threshold=0.6`: `EagerEndOfTurn` arrives **0.8 s before** each `EndOfTurn`, with the same transcript. At the mid-sentence pause it fires and is then cancelled by `TurnResumed`, as in Flux.
- Default `eot_threshold=0.7`: faster (+0.25 s after `<EOU>`), but the 0.7 s hesitation splits turn 2 into "I was thinking" | "Maybe next Friday…".
- This is now a model test (`test_three_turns_with_hesitation_flux_events`). All 59 tests pass.

#### Phase 3 findings
1. **The EOU model is quick and fairly semantic.**
   - It ended "…change fee be?" 0.16 s after the last word, and "…to Boston" after about 1.1 s.
   - But it also fires on a 0.7 s hesitation ("I was thinking …").
   - Clients choose the trade-off with `eot_threshold` (the hold time) or use eager mode. Suggested voice-agent defaults: `eager_eot_threshold=0.6`, `eot_threshold=0.9`.
2. **Turn-final punctuation is lost.** Nemotron emits "." / "?" only when the next word starts, so `EndOfTurn` transcripts end without punctuation. Possible fixes for Phase 6: send the punctuation from the start of the next turn as a late correction, or read Nemotron's punctuation logits at EOU time.
3. **The EOU model also fires in leading silence** (0.7 s into a stream). This is harmless: an `<EOU>` outside a turn is ignored.

### Phase 4 — Batched GPU scheduler (throughput)
- [x] Each round, take every stream that has a step ready and step them **together** (at most `OPENFLUX_MAX_BATCH`, default 64, per batch). No fixed tick: a round starts when the previous one ends, so one stream waits for nothing, and under load the batch fills up by itself while the previous one runs. Still one step per stream per round (no starving)
- [x] `ModelRunner.step(states)`: streams needing the same input shape (first step, steady state, short final chunk) form one batch. Caches are stacked along the batch dimension (dim 1; lengths dim 0), then **one** encoder call and **one** batched greedy RNNT decode per model. Tokens, token probabilities and the per-frame `<EOU>` log-prob are read from the batched alignment tensors in one GPU pass with one copy to the CPU
- [x] Errors: a stream whose own output is bad gets `INTERNAL` and the rest of its batch carries on. If the shared GPU call fails, the whole batch gets `INTERNAL` (states may be half-updated)
- [x] `/ready` reports steps, batches, mean and recent p95 batch time, mean batch size
- [x] `bench/batch_bench.py` (`--check`: batched vs one-at-a-time parity; `--sweep`: round time per batch size, with load guards) and `bench/profile_step.py` (`--split`: synced time per stage)
- [ ] Mixed precision: `OPENFLUX_PRECISION=bf16|fp16` (autocast, caches kept fp32) is wired in but **not yet tested** for accuracy or speed
- [ ] Batch the feature extractor across streams (8.8 ms per round at 8 streams, one preprocessor call per stream)
- [ ] Later option: CUDA graphs for the encoders (now most of the round)
- [ ] `bench/load_test.py`: N simulated real-time WebSocket clients. Report p50/p95 step latency, end-of-turn latency and GPU use
- [ ] Measure the limit above 16 streams (see the crash note below before running big sweeps)

**Done when:** a documented max number of streams per GPU at p95 step time < 80 ms (real time).

**Progress (2026-12-09, RTX 5070 Ti Laptop 12 GB, Docker image torch 2.8 cu128, fp32):**

Round = ingest 160 ms of audio into every stream + one batched step of both models (`bench/batch_bench.py --sweep`). A stream keeps up while a round is < 160 ms.

| Streams | Step p50 | Round p95 | ms per stream | × real time | GPU MB |
|---|---|---|---|---|---|
| 1 | 45 | 74 | 46.9 | 3.4 | 2969 |
| 4 | 48 | 83 | 12.8 | 12.5 | 3209 |
| 8 | 58 | 73 | 8.1 | 19.9 | 3517 |
| 16 | 65 | 93 | 5.0 | 32.1 | 4091 |

- **Correctness:** batched output = one-stream-at-a-time output on 16/16 clips with staggered starts (streams at different steps, EOU resets inside batches). Streaming still = offline on 73/73 LibriSpeech clips (5.65% WER). All 64 tests pass.
- **Server, 16 clients:** `tools/ws_client.py --realtime --concurrency-check` with 16 clips at once over WebSockets: **every stream token-identical to its solo run**, 0 errors, 0 dropped. Server p95 batch time 85 ms.
- The limit is above 16 streams and was not measured (the 2026-12-09 crash, below). Before batching was fixed, 16 streams took 385 ms per step (≈ 4 real-time streams).

#### Phase 4 findings
1. **NeMo's per-stream result conversion made batching useless.** `conformer_stream_step` → `batched_hyps_to_hypotheses` loops over streams in Python with several GPU syncs each and copies every frame's full scores to the CPU. RNNT decoding went from 5 ms (1 stream) to 62 ms (8 streams); the encoder only from 30 to 31 ms. We now call `encoder.cache_aware_stream_step` and the label-looping `decoding_computer` directly and read the batched tensors ourselves: decoding is 4 ms at 8 streams, and a round 82 ms instead of 235 ms.
2. **NeMo 2.5.0 bug: wrong alignment timestamps in the CUDA-graph decoder** when continuing from a previous state. `_fix_timestamps_for_iterative_decoding` *subtracts* the previous decoded length from alignment timestamps (the plain torch path adds it). We zero `decoded_lengths` in the merged state we pass in, so timestamps stay relative to the chunk; `frames_out` counts frames. Re-check this when upgrading NeMo.
3. **The decoder state per stream is NeMo's `LabelLoopingStateItem`** (replaces the stripped `Hypothesis`). Merge and split are NeMo's own `merge_to_batched_state` / `split_batched_state`; a `None` item (new stream, or the EOU model after a reset) starts from `<SOS>`.
4. **Where a round goes now (8 streams, 82 ms):** ASR encoder 36 ms, EOU encoder 23 ms, features 9 ms, decoding 8 ms, result extraction 2 ms. The encoders are mostly kernel-launch overhead at these batch sizes (they barely grow with the batch), so CUDA graphs or TensorRT are the next big step, then batched features.
5. **Heavy GPU runs crashed the dev laptop.** A sweep up to 128 streams (before finding 1 was fixed) brought the machine down: WHEA fatal hardware error + bugcheck `0x20001` HYPERVISOR_ERROR, under WSL2 GPU passthrough. It's below our code (hypervisor/driver/power), so: stop other GPU work first, start small, and use `batch_bench.py`'s guards (`--gpu-mem-fraction` caps GPU memory so it fails with OOM instead of spilling into shared memory; `--stop-ms` stops at the first too-slow batch size; `--pause` idles between sizes). Runs up to 16 streams have been fine.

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
    scheduler.py       GPU inference loop + batching         [P2→P4 ✓]
    turn.py            TurnManager state machine             [P3]
    audio.py           decoding, resampling, mulaw           [P3/P5]
    engine/
      features.py  model_runner.py  stream.py  models.py      [P1]
  scripts/download_models.py                                 [P0]
  tools/stream_wav.py                                        [P1]
  bench/batch_bench.py  profile_step.py                      [P4 ✓]
  bench/load_test.py                                         [P4]
  client/  (browser demo, AudioWorklet)                      [P3]
  tests/   unit (turn, protocol, audio) + e2e (needs GPU)
```
