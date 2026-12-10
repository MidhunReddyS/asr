# OpenVox: build plan

A self-hosted, ElevenLabs-compatible streaming text-to-speech service: text in as an LLM writes it,
audio plus character alignment out as soon as each sentence is ready. It runs open models on our
own GPU via Docker. It mirrors OpenFlux, the speech-to-text half: one swappable model adapter, one
scheduler that owns the model, and a commercial vendor's wire protocol, so clients only change a
URL.

```
 client ──ws/http──▶ API (FastAPI)            ──▶ VoiceContext (per reply / context_id)
   ElevenLabs          auth (xi-api-key),           TextBuffer: auto_mode / chunk schedule / flush
   protocol            stream-input, multi-         AudioEncoder: resample, pcm/ulaw/alaw/mp3
                       stream-input, HTTP x4        alignment -> ElevenLabs shapes
                                                         │ segments (sentences)
                                                         ▼
                                   Scheduler: N worker threads, earliest deadline first
                                   deadline = when this stream's listener runs out of audio
                                     └─ StreamingTTS adapter: kokoro (ONNX) | tone | <next>
```

## Phase 0–1 (2026-12-10): done

- The adapter interface (`openvox/tts/base.py`): `voices()`, plus `synthesize(request)`, which
  yields `AudioChunk`s with per-character timings relative to each chunk. Chunks cover the text
  exactly and end exactly at the chunk's end.
- Kokoro-82M through kokoro-onnx: 41 voices in en-us, en-gb, es, fr, hi, it and pt-br. Japanese
  and Mandarin voices need misaki G2P and are left out. Long sentences split at clauses past
  500 phonemes. The ~0.3 s of silence Kokoro puts at the start of every sentence is trimmed to
  30 ms, and the pause after it is set to 250 ms after a sentence or 120 ms after a clause.
- The `tone` adapter: no model and exact alignment, with a configurable simulated compute cost.
  It drives the tests and the server-only load test.
- The full ElevenLabs surface a voice agent uses: the four HTTP endpoints, `stream-input`,
  `multi-stream-input`, `/v1/voices` and `/v1/models`.
- API keys, JSON logs, graceful drain, `/stats`, the browser demo, Docker (GPU by default, CPU
  build arg), 23 tests, the Pipecat check and the load test.

### Findings

1. **Pipecat's message sequence** (pipecat-ai 1.6, logged on the server):
   - It opens a context with `{"text": " ", "context_id"}`.
   - It sends text sentence by sentence, then `flush` and `close_context` **immediately** at the
     end of every reply, while the audio for it is still being made.
   - On a barge-in it sends `close_context` again for every context it has open, including ones it
   already closed.

   An early rule ("when a new context opens, push the closed ones to the back") starved the end
   of reply 1 behind replies 2 and 3. It was replaced by: `close_context` right after a flush is
   the end of a reply, and everything is spoken. Any other `close_context` is a barge-in: unsent
   text and sentences not yet started are dropped. Verified: 0.00 s of audio after an interruption.
2. **Pipecat gives up on a context with no audio for 3 s** (`stop_frame_timeout_s`). Anything
   later is dropped as "unable to append audio to context". So first-audio latency is a hard
   requirement, not only a quality target.
3. **ONNX Runtime spin-waits** on every core between runs by default. On the laptop that delayed
   audio leaving the server by seconds (event loop starved) until spinning was turned off.
   First audio for "Hi!" went from more than 3 s to 0.69 s.
4. **Laptop CPU (12 threads, GTX 1050 Ti not used) is not a serving target.** Kokoro ran at RTF 0.6
   in the morning and 2.0–2.5 later the same day under other load. The CPU path is for the demo
   and development.
5. **Scheduler capacity matches theory.** On the server-only load test (tone adapter at 5% of real
   time, 1 worker), 16 simultaneous calls had 0 gaps with first audio p50 ~230 ms. At 24 calls it
   was over capacity (the limit for continuous speech is 1 / 0.05 = 20). The load test finds this
   limit, and it counts gaps only when the text was already there, so the LLM's own pauses are
   not blamed on the server.

## Phase 2: GPU numbers and a second model (next)

- Run on the RTX 5070 Ti (`docker compose up`):
  - Kokoro's RTF on the GPU, and first audio (expected well under 100 ms);
  - `bench/load_test.py` capacity with 1, 2 and 4 workers;
  - `tools/pipecat_elevenlabs_check.py`.
- A second adapter, to prove the swap and add what Kokoro lacks:
  - **Voice cloning and expressiveness:** Chatterbox (MIT), or F5-TTS (non-commercial weights:
    check the licence).
  - **Real incremental streaming:** Orpheus-3B (Apache-2.0, LLM + SNAC codec) on vLLM, or a
    newer streaming-text model. With these, first audio no longer waits for a whole sentence, and
    many streams can be batched into one LLM step (the scheduler would then call a batched
    `step()` the way OpenFlux's does).
- Kokoro through PyTorch (`kokoro` package) as an option: real per-phoneme durations, so alignment
  becomes `model` instead of `estimated`.

## Phase 3: production

- Text normalization before G2P: currency, dates, units, phone numbers, URLs and e-mails. Today
  espeak reads them as it can.
- `/v1/voices/add` (cloning from a sample) for adapters that support it, and pronunciation
  dictionaries (`pronunciation_dictionary_locators`).
- Opus output, and the `optimize_streaming_latency` and `previous_text`/`next_text` hints.
- Prometheus metrics, per-key usage (characters) for billing, and request recording for debugging.
