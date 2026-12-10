# OpenFlux — build plan

A self-hosted, Flux-style streaming speech-to-text service: audio in over a WebSocket,
**turn-aware** transcript events out (`StartOfTurn`, `Update`, `EagerEndOfTurn`,
`TurnResumed`, `EndOfTurn`), running open NVIDIA models on our own GPU via Docker.

The old code in `../` (server.py, asr_service.py, nemo_utils.py) is the reference for
NeMo cache-aware streaming. We reuse its ideas, not its structure.

---

## 1. Target architecture

> **Since Phase 5** the second model is gone: one swappable STT model (any adapter, `openflux/stt/`)
> runs on the GPU, and end of turn comes from Silero VAD + Smart Turn v3 on the CPU, plus the STT
> model's own end-of-utterance if it has one. The diagram and the confidence rules in section 2
> describe Phases 0–4; the current rules are in Phase 5 and `openflux/turn.py`.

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
(checked 2026-12), so Flux client code can be ported by changing the URL. API-key auth comes in Phase 6.

| Query param | Default | Meaning |
|---|---|---|
| `encoding` | `linear16` | `linear16` or `mulaw` (anything else gives `Error BAD_REQUEST`) |
| `sample_rate` | `16000` | 8000–48000. Any rate other than 16 kHz is resampled on the server (soxr, streaming) |
| `eot_threshold` | `0.7` (`OPENFLUX_DEFAULT_EOT_THRESHOLD`) | 0.5–1.0. Confidence needed for a model-triggered `EndOfTurn`. 1.0 means only timeout/manual end a turn |
| `eager_eot_threshold` | unset | 0.3–0.9, ≤ `eot_threshold`. Turns on `EagerEndOfTurn` / `TurnResumed` |
| `eot_timeout_ms` | `5000` | 500–60000. `EndOfTurn` (trigger `timeout`) after this long without new words |
| `model` | `flux-general-en` | Accepted for compatibility; ignored |
| `language_hint` | server default | Multilingual models only: the stream's language (`hi-IN`, or `hi` for its first locale; several = auto-detect). Unknown → `Error BAD_REQUEST`. Single-language models: `Warning UNSUPPORTED_PARAMETER` |
| `keyterm`, `redact`, `numerals`, `profanity_filter` | — | Not supported: the server sends `Warning UNSUPPORTED_PARAMETER` and ignores them |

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
`end_of_turn_confidence` (Phases 1–4; Phase 5 replaced these inputs with Smart Turn + VAD + the model's
own EOU, same idea) is built from **events**, because the raw `<EOU>` log-probability is not
calibrated (Phase 1 finding 4):
- When the EOU model emits `<EOU>`/`<EOB>` with no new words since, confidence becomes **0.6** (`OPENFLUX_EOU_CONFIDENCE`). It then rises linearly to 1.0 over **1.0 s** (`OPENFLUX_EOU_RAMP_SECONDS`) of continued silence.
- Before any `<EOU>`, silence alone raises it to at most 0.45 over 3 s. That can trigger eager mode but never `EndOfTurn`.
- Any new word resets it.

So `eot_threshold` acts as a **hold time after `<EOU>`**: 0.7 → +0.25 s, 0.8 → +0.5 s,
0.9 → +0.75 s. Fitting a properly calibrated score on conversational data is Phase 7.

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
4. **`<EOU>` probability is not a usable confidence as is.** Its log-probability is about −950 during speech, about −200 in silence and just before `<EOU>`, and 0 at `<EOU>`. Phase 3 needs a calibrated score (e.g. temperature/affine on the logit margin, fitted in Phase 7) to drive `eot_threshold` / `eager_eot_threshold`. The `<EOU>` token itself is the reliable signal: it fired 0.8 s and 0.3 s after the last word of each turn in the test clip.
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
- [x] End-of-turn confidence from `<EOU>` events plus silence (section 2). Each `Tick` keeps the raw per-frame `<EOU>` log-prob for Phase 7 calibration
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
2. **Turn-final punctuation is lost.** Nemotron emits "." / "?" only when the next word starts, so `EndOfTurn` transcripts end without punctuation. Possible fixes for Phase 7: send the punctuation from the start of the next turn as a late correction, or read Nemotron's punctuation logits at EOU time.
3. **The EOU model also fires in leading silence** (0.7 s into a stream). This is harmless: an `<EOU>` outside a turn is ignored.

### Phase 4 — Batched GPU scheduler (throughput)
- [x] Each round, take every stream that has a step ready and step them **together** (at most `OPENFLUX_MAX_BATCH`, default 64, per batch). No fixed tick: a round starts when the previous one ends, so one stream waits for nothing, and under load the batch fills up by itself while the previous one runs. Still one step per stream per round (no starving)
- [x] `ModelRunner.step(states)`: streams needing the same input shape (first step, steady state, short final chunk) form one batch. Caches are stacked along the batch dimension (dim 1; lengths dim 0), then **one** encoder call and **one** batched greedy RNNT decode per model. Tokens, token probabilities and the per-frame `<EOU>` log-prob are read from the batched alignment tensors in one GPU pass with one copy to the CPU
- [x] Errors: a stream whose own output is bad gets `INTERNAL` and the rest of its batch carries on. If a shared GPU call fails (features or model step), the whole batch gets `INTERNAL` (states may be half-updated)
- [x] **Batched features:** each round's new audio for every stream goes through **one** preprocessor call (`StreamingFeaturizer.push_many`; windows right-padded, per-item lengths), same frames as one stream at a time. 8.8 → 1.5 ms per round at 8 streams
- [x] **CUDA graphs for the encoders** (`OPENFLUX_CUDA_GRAPHS=1`, default on): the steady-state encoder step is captured once per batch-size bucket (1, 2, 4, 8, then every 8 up to `MAX_BATCH`) and replayed; a batch is padded up to its bucket. Bit-identical output. First and final chunks stay eager. All graphs share one memory pool
- [x] **Warm-up at start** (`Engine.warm_up`): captures the graphs and runs NeMo's CUDA-graph decoder once at the largest batch (finding 6). `/ready` turns 200 only after this
- [x] Mixed precision tested (`OPENFLUX_PRECISION=bf16|fp16`): **not used**, see finding 7
- [x] `/stats` (and `/ready` → `streams`): per 5 s window round p50/p95/max, batch p50/p95, mean batch size, share of time in rounds, audio × real time; totals; GPU memory (device and ours)
- [x] Browser demo shows live metrics: this connection's processing lag, word lag, end-of-turn delay; the server's streams, round time vs the 160 ms budget, memory and problems; two live charts
- [x] `bench/batch_bench.py` (`--check`: batched vs one-at-a-time parity; `--sweep`: round time per batch size, with load guards), `bench/profile_step.py` (`--split`: synced time per stage) and `bench/load_test.py` (N real-time WebSocket clients, guarded, ascending)
- [x] Measured up to 32 streams (the user's limit for this laptop): every stream keeps up, see below

**Done when:** a documented max number of streams per GPU at p95 step time < 80 ms (real time). **Done on the dev laptop:** 32 streams at 64 ms round p95 (below). The RTX 5070 server still needs its own run (`bench/load_test.py`).

**Configuration (env):** `OPENFLUX_MAX_SESSIONS` (default 32) caps open streams (extra connections get `AT_CAPACITY`, close code 1013). `OPENFLUX_MAX_BATCH` (default 64) caps one GPU batch. Graphs are captured for batches up to `min(MAX_BATCH, MAX_SESSIONS)`, so raising `MAX_SESSIONS` also raises start-up time and GPU memory.

**Results (2026-12-09, RTX 5070 Ti Laptop 12 GB, Docker image torch 2.8 cu128, fp32):**

Engine only (`batch_bench.py --sweep`; a round = ingest 160 ms of audio into every stream + one batched step of both models, all streams in lockstep):

| Streams | Before (eager, per-stream features) round p95 | Now round p50 / p95 | ms per stream | × real time | GPU MB (peak, ours) |
|---|---|---|---|---|---|
| 1 | 74 | 19 / 24 | 18.7 | 8.6 | 3013 |
| 16 | 93 | 52 / 55 | 3.3 | 48.6 | 4400 |
| 24 | — | 68 / 74 | 2.9 | 54 | 5440 |
| 32 | — (OOM) | 75 / 81 | 2.4 | 66 | 5730 |

Server, real-time clients (`bench/load_test.py --clients 1,8,16,24,32 --duration 30`; each client streams speech with pauses in 20 ms packets at real-time pace over `/v2/listen`, `eot_threshold=0.7`). Lags in ms, p50 / p95:

| Clients | Word lag | End of turn (model) | Processing lag | Round p50 / p95 (typical 5 s) | Round p95, worst 5 s | Mean batch | Errors |
|---|---|---|---|---|---|---|---|
| 1 | 40 / 200 | 1200 / 1388 | −40 / −40 | 23 / 28 | 258 | 1.0 | 0 |
| 8 | 40 / 200 | 1140 / 1560 | −40 / −20 | 21 / 25 | 234 | 1.7 | 0 |
| 16 | 60 / 220 | 1260 / 1506 | −20 / 0 | 30 / 43 | 161 | 3.9 | 0 |
| 24 | 80 / 260 | 1280 / 1560 | 0 / 40 | 47 / 59 | 246 | 8.6 | 0 |
| 32 | 100 / 280 | 1280 / 1540 | 20 / 40 | 57 / 64 | 222 | 15.2 | 0 |

- **32 users can speak at once on the laptop**: 0 errors, 0 dropped, rounds 64 ms p95 against a 160 ms budget. The limit is higher; it was not pushed past 32 on this machine.
- **Word lag** = audio sent − end of a newly shown word. **End of turn** includes the hold time (`eot_threshold` 0.7 → +0.25 s after `<EOU>`) and the EOU model's own delay; it barely changes with load. **Processing lag** = audio sent − `audio_window_end`; it reads ~60 ms low (finding 9).
- The "worst 5 s" column is the moment all clients connect within one second: their first chunks run eager (no graph), so a few rounds take 150–300 ms. Arrivals spread out in practice.
- **Correctness:** batched output = one-stream-at-a-time output on 16/16 clips (staggered starts, EOU resets inside batches), with batched features and CUDA graphs on. All 70 tests pass (with models).
- Per stage at 16 streams (`profile_step.py --split`, 64 ms round): encoder graphs (both models) 50 ms, decoding 6.6 ms, features 1.4 ms, result extraction 2.3 ms. The encoders are now the cost (TensorRT is Phase 8).

#### Phase 4 findings
1. **NeMo's per-stream result conversion made batching useless.** `conformer_stream_step` → `batched_hyps_to_hypotheses` loops over streams in Python with several GPU syncs each and copies every frame's full scores to the CPU. RNNT decoding went from 5 ms (1 stream) to 62 ms (8 streams); the encoder only from 30 to 31 ms. We now call `encoder.cache_aware_stream_step` and the label-looping `decoding_computer` directly and read the batched tensors ourselves: decoding is 4 ms at 8 streams, and a round 82 ms instead of 235 ms.
2. **NeMo 2.5.0 bug: wrong alignment timestamps in the CUDA-graph decoder** when continuing from a previous state. `_fix_timestamps_for_iterative_decoding` *subtracts* the previous decoded length from alignment timestamps (the plain torch path adds it). We zero `decoded_lengths` in the merged state we pass in, so timestamps stay relative to the chunk; `frames_out` counts frames. Re-check this when upgrading NeMo.
3. **The decoder state per stream is NeMo's `LabelLoopingStateItem`** (replaces the stripped `Hypothesis`). Merge and split are NeMo's own `merge_to_batched_state` / `split_batched_state`; a `None` item (new stream, or the EOU model after a reset) starts from `<SOS>`.
4. **The encoders were launch-bound, so CUDA graphs pay off.** Eager vs graph, per model step: ASR 28 → 10 ms and EOU 21 → 3 ms at 1 stream; 37 → 32 and 19 → 8 ms at 16; 52 → 50 and 19 → 13 ms at 32. Output is bit-identical. A round at 16 streams went from 65/93 to 52/55 ms (p50/p95).
5. **Heavy GPU runs crashed the dev laptop.** A sweep up to 128 streams (before finding 1 was fixed) brought the machine down: WHEA fatal hardware error + bugcheck `0x20001` HYPERVISOR_ERROR, under WSL2 GPU passthrough. It's below our code (hypervisor/driver/power), so: stop other GPU work first, start small, and use the guards (`batch_bench.py`: `--gpu-mem-fraction` caps GPU memory so it fails with OOM instead of spilling into shared memory, `--stop-ms`, `--pause`; `load_test.py`: ascending client counts, stops at the first errors or `--stop-lag-ms`). Runs up to 32 streams have been fine.
6. **NeMo's CUDA-graph decoder re-captures its graphs whenever a batch is larger than any before** (`LabelLoopingState.need_reinit`), ~0.8 s *per model*. The first load test failed on this: as clients joined, batches grew 1 → 3 → 8 and three ~1.7 s rounds put streams 5 s behind (`TOO_FAR_BEHIND`), although typical rounds took 23 ms. Fixed by running the decoder once at the largest batch during warm-up. It also pre-allocates for 375 encoder frames × 10 symbols per row (~0.5 GB for Nemotron at 32 streams, which made the first 32-stream sweep run out of memory); we set `INITIAL_MAX_TIME = 8` (our steps have ≤ 3 frames; a longer input only re-captures once).
7. **Mixed precision does not help here.** bf16: 15/16 clips identical to fp32 (0.53% WER vs fp32); fp16: 14/16 (0.79%). Neither is faster (eager, same session, step p50 at 1 / 16 streams: fp32 60 / 75 ms, bf16 77 / 72 ms, fp16 86 / 90 ms), because the encoders are launch-bound and autocast adds casts; it also rules out our fp32 CUDA graphs. Default stays fp32. Worth re-testing with TensorRT (Phase 8).
8. **"Share of time in rounds" is not a capacity measure.** Streams arrive at different moments, so under load the scheduler steps whoever is ready in back-to-back small batches; it reaches 100% at 16 clients while rounds are 30 ms. Capacity shows in round time against the 160 ms budget, and in processing lag.
9. **`audio_window_end` runs ~60 ms ahead of the audio received.** After the first 100 ms of audio (9 feature frames + 16 ms lookahead) the first step already outputs 2 encoder frames (160 ms); every later step keeps that 60 ms offset. It's the model's frame-timing convention (word times use it too), so client-side lags read ~60 ms low. Revisit with the Phase 7 latency evaluation.

### Phase 5 — Swappable STT models and VAD + Smart Turn turn detection
Goal: any streaming STT model plugs in through one adapter; end of turn comes from Silero VAD +
Smart Turn for every model (plus the model's own end-of-utterance signal when it has one). The
separate Parakeet EOU model is removed.

**Model-neutral STT interface (`openflux/stt/`)**
- [x] `stt/base.py`: `StreamingSTT` protocol. Per-stream state is owned by the caller; the adapter is shared and stateless. Batched `ingest(states, pcms)` / `step(states)`, `ready` / `done` / `backlog_seconds`, `close_input`, `warm_up(max_batch)`, `describe()`. Output per step: `SttUpdate(start, end, pieces, eou)` with `Piece(text, word_start, punct, time, prob)`: text pieces and times in seconds, no token ids or frames
- [x] Capabilities in `SttInfo`: sample rate, audio per step, own end-of-utterance signal (yes/no), punctuation
- [x] `stt/nemo/`: the current NeMo cache-aware RNNT code as the first adapter (features, `ModelRunner`, CUDA graphs, loading). Works for Nemotron streaming and other NeMo cache-aware RNNT models with settings only; a model with an `<EOU>`/`<EOB>` token reports it as `eou` (and resets its decoder, as that model family needs)
- [x] `OPENFLUX_STT_BACKEND` (default `nemo`) picks the adapter from a registry; `OPENFLUX_ASR_MODEL` the model. A new model family = one adapter module, nothing else changes
- [x] The scheduler, `/v2/listen`, the TurnManager and the demo only see the neutral types

**Turn detection (`openflux/engine/`, `openflux/turn.py`)**
- [x] Silero VAD (ONNX, CPU) on every stream, batched across streams each round: speech ≥ 0.5, silence < 0.35 (hysteresis); gives the silence length at each step
- [x] Smart Turn v3.2 (ONNX CPU int8, BSD-2) runs once per pause: after 200 ms of VAD silence, on the last ≤ 8 s of the turn's audio, in a worker thread (never blocks GPU rounds); gives P(turn complete)
- [x] Combining the signals into `end_of_turn_confidence` ("fastest for eager, more for final"):
  - Smart Turn's probability (lowered if the last word is a filler/conjunction like "and", "um")
  - the model's own end-of-utterance: 0.6 alone (eager range); with Smart Turn agreeing (P ≥ 0.5) at least 0.8; if Smart Turn says "incomplete", the average of the two. Only with Smart Turn off does VAD silence (≥ 200 ms) confirm it (finding 4)
  - after any of these, confidence rises to 1.0 over 3 s of continued silence (fallback for "incomplete")
  - silence alone (no decision yet) stays ≤ 0.45: eager possible, never `EndOfTurn`; `eot_timeout_ms` still applies
  - `EndOfTurn` at `eot_threshold` (default 0.7), `EagerEndOfTurn` at `eager_eot_threshold`
- [x] Remove the separate EOU model and its code (lockstep stepping, shared features check, EOU resets); `OPENFLUX_EOU_MODEL` goes away

**Swap test, image, measurement**
- [x] Swap test with settings only: Parakeet realtime EOU 120m as the main STT model (it has its own `<EOU>`)
- [x] Nemotron with 80 ms chunks (`OPENFLUX_ASR_ATT_CONTEXT=70,0`), now possible without the EOU model: word lag vs capacity
- [x] Models baked into the image at build time: **skipped**, it would not make starts faster (finding 8)
- [x] Measure against Phase 4 on the same audio: end-of-turn latency, cut-offs on the hesitation clip, word lag, capacity (load test up to 32 clients)

**Done when:** `three_turns.wav` still gives exactly 3 correct `EndOfTurn`s, end of turn after clearly finished sentences is well under the Phase 4 1.2 s, and swapping the main model is a settings change.

**Done:** all three. Same three files, same laptop (RTX 5070 Ti Laptop 12 GB), `tools/stream_wav.py` (deterministic) and the live server give the same events.

**Results.** End of turn, measured from the last word's end (`eot_threshold` 0.7, eager 0.5):

| Turn | Phase 4 (Nemotron + EOU model) | Nemotron 160 ms | Nemotron 80 ms (`70,0`) | Parakeet EOU 120m as the STT |
|---|---|---|---|---|
| three_turns 1 "…flight to Boston" | ~1.2 s | **0.40 s** | **0.24 s** | 1.28 s (+ "Hi" as its own turn) |
| three_turns 2 (0.7 s hesitation inside) | ~1.2 s, not cut | 1.28 s, not cut | 1.12 s, not cut | 1.20 s, not cut |
| three_turns 3 "…change fee be" | ~1.2 s | 1.12 s | 1.04 s | 1.12 s |
| two_turns (4 turns) | ~1.2 s | 0.32–0.56 s | 0.24–0.40 s | 0.48–0.56 s |

When Smart Turn is confident (P ≥ 0.7) the turn ends 0.25–0.55 s after the last word; when it is unsure (P 0.45–0.55 on two of the synthetic questions here) the silence fallback ends it after ~1.1–1.3 s. Mid-sentence hesitations scored 0.01–0.04: no cut-offs. Calibrating on real conversations is Phase 7.

Server, real-time clients (`bench/load_test.py --clients 1,8,16,24,32 --duration 30`, Nemotron 160 ms, same tracks as Phase 4; p50 / p95 in ms, Phase 4 in brackets):

| Clients | Word lag | End of turn | Round p50 / p95 | Round p95, worst 5 s | Mean batch | Errors |
|---|---|---|---|---|---|---|
| 1 | 20 / 200 (40 / 200) | 340 / 448 (1200 / 1388) | 16 / 21 (23 / 28) | 208 | 1.0 | 0 |
| 8 | 40 / 200 (40 / 200) | 300 / 1212 (1140 / 1560) | 14 / 19 (21 / 25) | 206 | 1.3 | 0 |
| 16 | 40 / 200 (60 / 220) | 400 / 1898 (1260 / 1506) | 20 / 26 (30 / 43) | 209 | 2.2 | 0 |
| 24 | 60 / 220 (80 / 260) | 400 / 1594 (1280 / 1560) | 35 / 39 (47 / 59) | 106 | 5.1 | 0 |
| 32 | 80 / 240 (100 / 280) | 420 / 1420 (1280 / 1540) | 44 / 50 (57 / 64) | 164 | 9.2 | 0 |

- **32 users at once, 0 errors, rounds 50 ms p95 against the 160 ms budget** (Phase 4: 64 ms): one STT model per round instead of two in lockstep; Silero VAD on CPU adds ~1 ms per round. GPU memory 6.8 GB at 32 (Phase 4: similar).
- **End of turn p50 is 3–4× lower at every load.** The p95 tail (1.2–1.9 s) is the audio, not the load (finding 10).
- Smart Turn under 16 clients: 71 calls in 30 s, queue wait p50 / p95 0.2 / 0.7 ms, run 38 / 47 ms (now in `GET /stats` → `smart_turn`). Two worker threads are far from busy.

Other numbers: streaming = offline transcript on 73/73 LibriSpeech clips (WER 5.65%; at 80 ms 72/73, 6.00%, single stream 5.0× vs 7.8× real time); batched = solo on 8/8 clips; 78 tests pass with models.

#### Phase 5 findings
1. **Smart Turn needs zero padding at the START, and only the current turn's audio.** The model card says pad at the start; Pipecat's `inference.py` pads at the end. With end padding every clip scored ~0.95 (useless). Feeding the last 8 s regardless of turns pulled the previous turn in and dropped complete sentences to 0.10. Turn boundaries come from the TurnManager's own `EndOfTurn` (`end_turn`), not from Smart Turn's verdict: after a "Hi," pause (P 0.62, not an end) or a fallback end, the verdict-based boundary was wrong both ways.
2. **STT word times lag the VAD by up to ~2 steps.** A word's time is when the model emitted it; "be" in "…fee be" was stamped 0.11 s after the VAD pause start, so a 0.1 s "already went on" window threw the verdict away. Now 0.35 s; a real resumption also resets the VAD silence.
3. **Smart Turn runs once per pause, off the GPU path.** CPU int8: 82 ms median per call on 1 thread (2 threads: slower, 109 ms); the fp32 ("gpu") file: 118 ms on CPU, a little more accurate on some clips (`OPENFLUX_SMART_TURN_MODEL`). Results come back as their own event, so they never wait for the next step.
4. **An EOU model's own end-of-utterance fires at hesitations.** As the main STT, Parakeet EOU emitted `<EOU>` after "I was thinking" and "…Friday morning"; letting "EOU + 200 ms VAD silence" end the turn split one turn into three. Now the model's EOU alone stays in the eager range; it becomes final only when Smart Turn agrees, and Smart Turn's "incomplete" (0.03) wins over it. (Fastest signal for eager, more evidence for final.)
5. **With eager on, every `EndOfTurn` is announced by an `EagerEndOfTurn`**, also when confidence jumps past both thresholds at once (a confident Smart Turn verdict). Voice agents start the LLM on the eager event.
6. **Smart Turn's weak spots on our clips**: a lone "Actually" followed by a 0.4 s pause scored 0.92 (a split turn; the fp32 model: 0.82), and two complete synthetic questions only 0.47–0.54. Both are inputs for Phase 7 calibration (threshold, filler list, maybe the fp32 model).
7. **80 ms steps needed a NeMo detail.** At `70,0` the first chunk is one feature frame, so the pre-encode cache for the second step is shorter than the 9 frames the encoder needs; NeMo's own buffer left-pads it with zeros, our runner did not (crash). Fixed. 80 ms ends turns ~0.1–0.15 s sooner at +0.35% WER and twice the GPU steps per stream; 160 ms stays the default.
8. **Baking models into the image would not make starts faster.** A start with the models volume filled takes ~17 s: imports 4.9 s, model load 8.9 s, VAD + Smart Turn 0.3 s, CUDA-graph warm-up 3.2 s; nothing is downloaded. Baking would add 2.3 GB per model to a 14 GB image and re-download on every rebuild. Only a brand-new machine's first start would gain. Changing `OPENFLUX_ASR_MODEL` in `.env` + restart already works; `scripts/download_models.py` pre-fetches.
9. **A race in the scheduler (from Phase 2):** a stream announced `ClosedEvent` before leaving the active set, so a test could see it closed but still counted. It now leaves first.
10. **The end-of-turn p95 tail comes from the audio, not the load.** Replaying the same 16 load-test tracks offline (no load, deterministic) gives the same spread: p50 400 / p95 1808 ms vs 400 / 1864 ms live at 16 clients. 13 of 67 turns took > 0.8 s; they are LibriSpeech audiobook excerpts, many cut mid-thought ("…that many phases of feeling"), where Smart Turn says "incomplete" and the 3 s silence fallback ends the turn. Conversational audio is the real test (Phase 7).
11. **Live mic test: turns cut mid-word ("Hyder" | "abad", "Chen" | "nai") and then sentences merged.** Found by replaying sessions saved with `OPENFLUX_RECORD_DIR` (each session's audio + events). On mic speech Nemotron emits words up to ~0.8 s after they are spoken (any lookahead, even 560 ms; on the synthetic clips almost no delay, so the tests missed it), and can pause mid-word for a step. The VAD and Smart Turn were right ("…to Chennai" was complete and the audio silent), but the text was not out yet; the late pieces were then taken as the speaker resuming, which dropped the verdict, and only the slow fallback was left. Fixes: (a) **finalize**: when a turn is about to end, the TurnManager asks the engine to flush the STT as at end of input (`StreamingSTT.finalize`; the NeMo adapter runs its final step on a copy of the featurizer's held-back frames, then restarts the model at the same audio position for the next turn); the flush returns the whole last word and its punctuation at once (one extra step, ~20 ms), and EagerEndOfTurn/EndOfTurn go out on the complete text. Without finalize support: wait until no new text for one step. (b) Resumption is decided by the VAD hearing new speech after the judged pause, never by when the STT emits text. All recorded sessions now end once per sentence with the full text ("Can you book me a slide from Hyderabad to Chennai?"), ~0.55 s after the speech stops; live = replay. The demo page's default `eot_threshold` is now 0.7 (was 0.9).
12. **"End of turn" was measured from the wrong point, and the flush wasn't batched.** Every end-of-turn figure (demo page, `load_test.py`, `stream_wav.py`) was timed from the last word's `end`. That is when the STT *emitted* the word: on mic speech up to ~0.8 s after it was spoken, and since finalize, the flush itself. So the figure read ≤ 0 after a flush and too high otherwise. Fixes: (a) words that come out while the VAD hears a pause are stamped no later than the pause start, so `words[].end` is where the speech stopped (`TurnManager._time_pieces`); (b) the demo page times end of turn from where the mic level last rose 15 dB over the background noise, and `load_test.py` from the last 20 ms frame above -40 dBFS in the audio it sends. Both now include fallback ends; neither depends on server time stamps. (c) The flush was one GPU step per stream (8 flushes in one round: 203 ms). Short final chunks are now zero-padded to one length with per-stream lengths (`runner.step`), so 8 flushes take 36 ms. (d) After a flush the model restarted with a "first chunk" step, which can't share the batch or the CUDA graph. It now restarts in steady state: zero pre-encode cache plus `shift - first_chunk` zero frames in front, which the encoder drops. The step is ready after the same 9 frames as a new stream, and transcripts are unchanged on every recording. Result (`load_test.py --clients 1,8,16`, real end of speech → EndOfTurn, p50 / p95 ms): 1 client 480 / 497, 8 clients 500 / 1712, 16 clients 560 / 1556, 0 errors. Round p95 at 16 is 33–49 ms (53–76 before (c)+(d); ±15 ms between runs). The p95 tail is turns where Smart Turn is unsure and the silence fallback ends them (~1.1–1.4 s). Numbers from earlier tables in this file used the old measure and aren't comparable.
13. **End-of-turn latency, measured live on the mic recordings (`bench/eot_bench.py`: recordings + test clips streamed at once in real time, from the real end of speech to EndOfTurn).** Baseline: p50 460 ms, p95 1150 ms, and **under load two_turns merged "Hello." / "Actually." into the next sentence**. Alone it didn't. Two causes, both load-dependent: (a) the flush took all the audio received by the time it ran, which after a 0.34 s pause already held the next sentence's first word ("Hello, I. I would…"). It now ends at the TurnManager's `now` (`finalize_until`: all silence, as heard by the VAD), and later audio goes to the fresh model. (b) Smart Turn was checked only at STT steps (every 160 ms), and only for a pause still going on. With audio arriving in bursts, a short pause had often ended by then and was never judged. It is now checked on every packet, for every pause of ≥ `stop_s`, ended or not (`VadState.first_pause_after`), and the TurnManager decides in STT time whether a verdict still applies. (c) When Smart Turn is unsure (0.3 ≤ P < 0.8) it is asked once more at 0.6 s into the pause; with more silence it is usually decisive (0.54 → 0.92, 0.47 → 0.94). It is not re-asked after a clear "incomplete": more silence alone pushed a mid-sentence hesitation from 0.03 to 0.84. Result: **p50 340 ms, p95 ~525 ms, max ~620 ms, every turn correct** (two runs). Tried and rejected: `stop_s` 100 ms (p50 270 ms) and 150 ms both cut "Can you book me a flight from Hyderabad | to Chennai" at the speaker's short breath, so 200 ms stays. Not done: a speculative flush at the pause start (would have to cut at pause + 0.2 s, which loses the sentence's final punctuation; ~40 ms) and Smart Turn on the GPU (36 ms on CPU now; ≤ 25 ms to gain, needs onnxruntime-gpu). `load_test.py --clients 1,8,16`: end of turn 420 / 457, 420 / 1015, 460 / 1388 ms (was 480 / 497, 500 / 1712, 560 / 1556); round p95 at 16: 46 ms; Smart Turn 115 calls in 30 s at 16 clients, no queueing.
14. **Phrase boosting (`OPENFLUX_BOOST_PHRASES` / `OPENFLUX_BOOST_FILE`, `OPENFLUX_BOOST_ALPHA`).** NeMo 2.5's GPU phrase boosting is built into the same label-looping RNNT decoder we use: a token tree of the phrases adds a bonus to the logits while the text is on the way to a phrase. Its state is per stream (`LabelLoopingStateItem.fusion_state_list`), carried by NeMo's merge/split, so it works with our batching and resets with the model after a flush. On the mic recordings: alpha 0.5 fixed "Chennai to Hydro" → "Hyderabad"; 1.0 also "book me a slide" → "flight"; "Shenhai" stayed even at 2.0, because it starts with a different token, and boosting only pulls toward a phrase once its first piece is in play. Nothing else changed in any transcript. LibriSpeech, 73 clips, with 7 travel phrases that never occur there: WER 5.65% → 5.57%, streaming = offline 73/73, so no forced insertions. Speed: no change (load test 1/8/16: round p95 21/19/43 ms, end of turn and word lag the same; live end of turn p50 340 ms). One catch: inside NeMo's CUDA-graph decoder the boosting kernel must be the Triton one, and Triton needs a C compiler to build its launcher, so the image now has `gcc` + `libc6-dev` (the PyTorch kernel has a data-dependent loop that can't be captured: "operation not permitted when stream is capturing"). Without a compiler the server falls back to the decoder without CUDA graphs, with a warning. Limits: one list for all connections (NeMo builds one tree per decoder); per-connection `keyterm` would need a tree per stream.

### Phase 6 — Production hardening
- [x] API keys (hashed, from env var or file) and per-key concurrency limits (`openflux/auth.py`, `gate.py`)
- [ ] Prometheus `/metrics`: active streams, step latency, queue depth, real-time factor, error counts (later)
- [x] Structured JSON logs with `request_id` (`openflux/logs.py`). Graceful shutdown: stop accepting connections, let live sessions finish (`openflux/serve.py`)
- [ ] `mulaw` 8 kHz telephony input and resampling (later; `mulaw` decoding already works)
- [ ] TLS through a reverse proxy (Caddy/nginx) in a second compose file (later). [x] WebSocket timeouts: ping 20 s, idle 30 s (`KeepAlive`), 1 MiB message cap

#### Phase 6 notes
- **uvicorn closes every WebSocket at once on SIGTERM** (code 1012, see `Server.shutdown`), so a plain restart cut live conversations mid-sentence. `openflux/serve.py` subclasses `uvicorn.Server`: the first signal starts a drain (new sessions refused with `SHUTTING_DOWN` / close 1013, `/ready` 503, live sessions get `Warning SERVER_SHUTTING_DOWN`), polled from uvicorn's 100 ms `on_tick`; uvicorn's own shutdown runs only once the sessions have ended or `OPENFLUX_SHUTDOWN_GRACE_SECONDS` passed. Compose's `stop_grace_period` (40 s) is above it.
- **Keys** are checked before the handshake is accepted (closing before `accept` makes the client see HTTP 403, as Deepgram rejects a bad key), from `Authorization: Token|Bearer` or, for browsers, the subprotocol pair `token, <key>` (the server then accepts with subprotocol `token`; it does so even with auth off, since a browser drops a connection whose offered subprotocol isn't picked). Only SHA-256 hashes are kept. Per-key open-stream counts live in the `KeyStore`, released when the session ends however it ends.
- **Logs**: every logger, uvicorn's included, goes through one root handler; `request_id` comes from a contextvar set at the start of a session, so the session's tasks inherit it (scheduler-thread lines don't carry it).

### Phase 7 — Evaluation and SDK
- [x] Eval harness: `bench/make_turn_set.py` (labelled set: Kokoro TTS, 36 conversations / 180 turns / 120 mid-sentence hesitations, 6 voices) and `bench/turn_eval.py` (live: end-of-turn latency, false cutoffs, missed turns, start-of-turn latency, eager waste, WER). `bench/smart_turn_pauses.py`: Smart Turn's P on every labelled pause (CPU only)
- [x] Calibrate the default thresholds on it (below). Defaults unchanged: `eot_threshold` 0.7
- [ ] Optional: run the same audio through Deepgram Flux and compare side by side (skipped)
- [x] SDK = Pipecat's own `DeepgramFluxSTTService` with `url` pointed at OpenFlux (drop-in, no client code). `tools/pipecat_flux_check.py` runs a WAV through it and the LLM user aggregator, as a bot sees it

#### Phase 7 findings (2026-12-10)
15. **Pipecat's `DeepgramFluxSTTService` works unchanged** (pipecat-ai 1.14): Connected, StartOfTurn / Update / EagerEndOfTurn / TurnResumed / EndOfTurn, Configure, CloseStream, 8 and 16 kHz. All 17 turns of 2 test clips + 7 mic recordings reached the LLM aggregator with the right finalized transcript; STT usage metrics reported (Pipecat computes all Flux metrics client-side; TTFB is off for Flux). `keyterm` is ignored with a Warning (server-side boosting instead).
16. **StartOfTurn was late: 0.6-1.4 s after the voice started**, because a turn began with the STT's first word (emitted ~0.8 s after it is said). Pipecat interrupts the bot on StartOfTurn, so the bot talked over the user that long. Now a VAD starts the turn after 200 ms of speech (`OPENFLUX_TURN_START_MS`): 0.2-0.42 s. A turn without words ends with an empty EndOfTurn (`no_words`) after a flush.
17. **Silero 6.3 calls a mouse click speech** (P 0.86 for 0.3 s); Pipecat's Silero (a 5.x build) gives it 0.00 and has far fewer noise blips, at the same onsets. A false start is costly in Pipecat: the bot is interrupted and the turn stays open until `user_turn_stop_timeout` (5 s), since Pipecat's stop strategy waits for text. But Silero 5 holds "speech" 40-350 ms longer at sentence ends. So starts use Pipecat's model (`/opt/silero/silero_vad_v5.onnx`, md5-checked from the pipecat-ai wheel) and pauses keep Silero 6.3.
18. **Smart Turn says "complete" at many mid-sentence pauses**: P >= 0.7 at 41% of hesitations after 0.2 s and 64% after 0.6 s (real ends: 88-90%). 39% of hesitations were cut ("I live at", "What time is"). The STT's punctuation is a better text signal: 178/180 real ends get a final . ? ! after the flush, fragments don't. A flushed transcript without it now counts as unfinished (Smart Turn's P halved, as for a trailing "and"/"um"); the flush is asked for on Smart Turn's P alone, before the text check (else the stale pre-flush text, e.g. "...when I", blocked its own flush). A longer word list (prepositions, auxiliaries) was tried and dropped: "log in", "yes I do" end sentences.
19. **Result at eot_threshold 0.7**: false cutoffs 47 -> 35 of 120 (fragments 15 -> 3, only after pauses > 1.2 s); end of turn p50 333 ms, p90 523 ms (was 438: two real ends the model left unpunctuated); WER 2.6%. The rest are complete clauses ("Could you send the receipt?" + pause + "to my email address?"), which a listener would also take as finished.

| eot_threshold | false cutoffs / 120 | EOT p50 | EOT p90 |
|---|---|---|---|
| 0.5 | 71 | 328 ms | 409 ms |
| 0.6 | 59 | 332 ms | 446 ms |
| **0.7** | **35** | **333 ms** | **523 ms** |
| 0.8 | 29 | 346 ms | 741 ms |
| 0.9 | 27 | 355 ms | 2326 ms |

20. **EagerEndOfTurn barely leads**: with eager 0.5, 247 eager events (35 withdrawn) but almost no time before EndOfTurn, because the flush makes confidence jump past both thresholds at once. Worth revisiting (an eager event before the flush) if eager responses matter.
21. The set is TTS with exact labels; hesitations are silences inserted at word boundaries. Real speakers hesitate with fillers and drawn-out syllables, so treat the cutoff numbers as relative, and re-check with recorded conversations.

### Phase 8 — Later
- Multilingual: done (2026-12-10), see "Multilingual models" below; still to measure on the server
- TensorRT / ONNX export for more streams per GPU
- Several GPUs: one scheduler per GPU, and a load balancer that keeps each WebSocket on one GPU
- Custom vocabulary / keyword boosting

### Multilingual models (2026-12-10)
- `nvidia/nemotron-3.5-asr-streaming-0.6b`: same cache-aware FastConformer-RNNT as Nemotron 0.6b, 40
  language-locales, plus a **language-ID prompt**: a one-hot language index is concatenated to every
  encoder output frame and projected back (`prompt_kernel`) before decoding. NeMo 3.0
  (`EncDecRNNTBPEModelWithPrompt`) does this in `forward()` / `conformer_stream_step` for one language
  per call. Our runner calls the encoder directly (batching, CUDA graphs), so it applies the prompt
  itself, **one language per stream** in the same batch (`ModelRunner._apply_prompts`, unit-tested
  against NeMo's formula). The encoder and its CUDA graphs are unchanged; the prompt step runs eagerly.
- Language per connection: `language_hint` → `Session(language=)` → `Engine.new_stream` →
  `StreamingSTT.new_state(language=)`. Default `OPENFLUX_DEFAULT_LANGUAGE` (empty = `auto` if the model has it).
- `<xx-XX>` language tags the model writes are removed from the text and reported as `TurnInfo.language`.
- NeMo pinned to **3.0.0** (2.5.0 can't build the prompt model). 3.0's label-looping decoder returns
  `(hyps, state)` and keeps the per-step alignments (blanks, logits) in `hyps`; `runner._decode` handles
  both versions. Verified on the dev laptop (cu126 image, English Nemotron): all model tests pass, and
  streaming = offline on **73/73** LibriSpeech clips (5.65% WER), as on 2.5.0. The prompt path ran end to
  end on the real model with a stand-in projection (`test_multilingual_prompt_path_end_to_end`): two
  streams in one batch, each with its own language.
- **Not yet verified:** the model itself, because Hugging Face was unreachable from the dev laptop. Run
  `tools/check_multilingual.py` on the server (streaming must equal offline transcribe(), as in Phase 1)
  and record capacity. Indian-language coverage (Telugu etc.) is not confirmed: `/ready` lists the codes.

---

## 4. Target layout

```
openflux/
  PLAN.md  README.md  requirements.txt  Dockerfile  docker-compose.yml  .env.example
  openflux/
    config.py          settings (env)                        [P0]
    protocol.py        wire event models                     [P0]
    app.py             FastAPI app, /health /ready /stats /v2/listen [P0→P4]
    session.py         per-connection session                [P2]
    scheduler.py       GPU inference loop + batching         [P2→P4 ✓]
    turn.py            TurnManager: turn events from STT + turn signals [P3→P5]
    audio.py           decoding, resampling, mulaw           [P3]
    stt/
      base.py          model-neutral StreamingSTT interface   [P5]
      __init__.py      adapter registry (OPENFLUX_STT_BACKEND) [P5]
      nemo/            adapter, features, runner, loading     [P1→P5]
    engine/
      stream.py        Engine: STT adapter + VAD + Smart Turn [P5]
      vad.py  smart_turn.py  build.py  replay.py              [P5]
  scripts/download_models.py                                 [P0]
  tools/stream_wav.py                                        [P1→P5]
  bench/batch_bench.py  profile_step.py                      [P4 ✓]
  bench/load_test.py                                         [P4 ✓]
  client/  (browser demo, AudioWorklet)                      [P3]
  tests/   unit (turn, protocol, audio) + e2e (needs GPU)
```
