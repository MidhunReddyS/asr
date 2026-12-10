# OpenVox

Self-hosted, ElevenLabs-compatible **streaming text-to-speech** on open models. It is the speaking
half of [OpenFlux](../openflux) and is built the same way: any TTS model sits behind one adapter
interface (default: **Kokoro-82M**, Apache-2.0, via ONNX Runtime on GPU or CPU), one scheduler
shares the model across every stream, and the wire protocol is ElevenLabs', so existing clients
(Pipecat's `ElevenLabsTTSService`, ElevenLabs SDKs, plain HTTP) only change the URL.

**Status:** Phase 1 is done (PLAN.md). HTTP and both WebSocket APIs work, with character
alignment, pcm / μ-law / A-law / mp3 output, API keys, graceful shutdown and a browser demo.
**Pipecat's real `ElevenLabsTTSService` passes all three turns with only `url` changed**: a normal
reply, a barge-in, and another reply (`tools/pipecat_elevenlabs_check.py`). Next: GPU numbers on
the RTX 5070 Ti and a second adapter (Phase 2).

## Run (GPU server)

```bash
cp .env.example .env
docker compose up --build
curl localhost:8001/health
curl localhost:8001/ready      # 503 until Kokoro is downloaded (~330 MB, first start only) and loaded
```

No GPU: `ORT=cpu docker compose up --build` and `OPENVOX_DEVICE=cpu` in `.env`. Kokoro runs at
RTF 0.6–2 on a laptop CPU (it varied with load during testing), which is enough for a demo but not
for serving.

## Use it

- **Browser demo:** `http://<server>:8001/`. Pick a voice and press **Speak**. Text is streamed the
  way an LLM types it; the page shows time to first audio and playback gaps, and highlights words
  from the alignment.
- **Pipecat:** use OpenVox as a drop-in for `ElevenLabsTTSService` by pointing `url` at the server.
  `voice` is an OpenVox voice id (`GET /v1/voices`), or an ElevenLabs id mapped with
  `OPENVOX_VOICE_ALIASES`:

  ```python
  tts = ElevenLabsTTSService(api_key=os.getenv("OPENVOX_API_KEY") or "none",
                             url="ws://<server>:8001",
                             settings=ElevenLabsTTSService.Settings(voice="af_heart"))
  ```

  Word timestamps (`TTSTextFrame`), `TTSStarted`/`TTSStopped`, interruptions and keep-alives all
  work. `model` is accepted and ignored.
- **HTTP:**

  ```bash
  curl -X POST "localhost:8001/v1/text-to-speech/af_heart/stream?output_format=mp3_44100_128" \
       -H "xi-api-key: $KEY" -H "content-type: application/json" \
       -d '{"text": "Hello from OpenVox.", "voice_settings": {"speed": 1.1}}' --output hello.mp3
  ```

| Endpoint | What |
|---|---|
| `POST /v1/text-to-speech/{voice_id}` | the whole file |
| `POST /v1/text-to-speech/{voice_id}/stream` | audio bytes as each sentence is made |
| `POST /v1/text-to-speech/{voice_id}/with-timestamps` | `{audio_base64, alignment, normalized_alignment}` |
| `POST /v1/text-to-speech/{voice_id}/stream/with-timestamps` | the same, one JSON line per chunk |
| `WS /v1/text-to-speech/{voice_id}/stream-input` | one context per socket: text in as it is written, audio + alignment out |
| `WS /v1/text-to-speech/{voice_id}/multi-stream-input` | many `context_id`s per socket (what Pipecat uses) |
| `GET /v1/voices`, `/v1/voices/{id}`, `/v1/models` | discovery, in ElevenLabs' shapes |
| `/health`, `/ready`, `/stats` | liveness, readiness (503 while loading or draining), live load |

The WebSocket message shapes are documented at the top of `openvox/ws.py`. `output_format`:
`pcm_8000|16000|22050|24000|32000|44100|48000`, `ulaw_8000`, `alaw_8000`, `mp3_<rate>_<kbps>`.

### How text becomes speech

- **Buffering** (`openvox/text.py`, ElevenLabs' rules). With `auto_mode=true` there is one segment per
  sentence, so the first sentence plays while the rest is still being written. Otherwise
  `chunk_length_schedule` applies, and `flush` speaks whatever is buffered.
- **Scheduling** (`openvox/scheduler.py`). Worker threads own the model. The next piece of work
  always goes to the stream whose listener will run out of audio soonest. A new reply's first
  sentence therefore jumps ahead of streams that already have seconds of audio buffered, and
  under load every stream slows down evenly instead of one starving.
- **End of a reply versus a barge-in.** Pipecat ends every reply with `flush` + `close_context`,
  and everything already sent is then spoken. A `close_context` that doesn't follow a flush, or a
  second one for the same context, is a barge-in: unsent text and sentences not yet started are
  dropped, so no compute is spent on audio nobody will hear.
- **Alignment.** Kokoro's ONNX export reports no durations, so character times are spread over
  each word's phonemes inside the measured speech. They are accurate to about a word. Every chunk's
  characters end exactly at the chunk's end, so clients that add the spans up never drift.

## Swap the TTS model

Set it in `.env` and restart. Nothing else changes.

```bash
OPENVOX_TTS_BACKEND=kokoro      # adapter registry: openvox/tts/__init__.py
OPENVOX_TTS_BACKEND=tone        # no model: tones with exact alignment (tests, load tests of the server)
```

Another model family needs one new adapter: a class in `openvox/tts/<name>/adapter.py` that
implements `openvox.tts.base.StreamingTTS`, registered in `BACKENDS`. It provides `voices()`, plus
`synthesize(request)`, which yields audio chunks with their characters' timings. A model that
streams tokens should yield small chunks as it goes. The scheduler, text buffering, encoders and
APIs work with any adapter unchanged.

## Develop locally

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest                                              # 23 tests, no model needed (tone adapter)
# a local server on Kokoro, CPU, with model files you already have:
OPENVOX_DEVICE=cpu OPENVOX_DOWNLOAD_MODELS=0 OPENVOX_KOKORO_MODEL=.../kokoro-v1.0.onnx \
  OPENVOX_KOKORO_VOICES=.../voices-v1.0.bin OPENVOX_LOG_FORMAT=text python -m openvox.serve
```

## Tests and tools

```bash
pytest
# Pipecat's own ElevenLabsTTSService against a running server (run with a Pipecat project's Python):
<pipecat venv>/python tools/pipecat_elevenlabs_check.py --url ws://localhost:8001 --wav out.wav
# N simultaneous voice-bot calls (LLM-speed text, real-time playback); stops at the first step that fails:
python bench/load_test.py --url ws://localhost:8001 --clients 1,8,16,32 --duration 30
```

## Access, logs and restarts

These work like OpenFlux's, with ElevenLabs' header:
- **API keys:** `OPENVOX_API_KEYS` / `OPENVOX_API_KEYS_FILE`. Only SHA-256 hashes are stored.
  `python scripts/new_api_key.py <name> [max_sessions]` makes a key. Clients send it as
  `xi-api-key`, as `Authorization: Bearer`, or (in browsers) as `xi_api_key` in the first
  WebSocket message.
- **Logs:** one JSON line each, with a `request_id`. Each socket ends with a `session ended` line
  that records its contexts, characters, audio seconds and first-audio time.
- **Restarts:** on SIGTERM, new work is refused (`/ready` returns 503) and live sessions get up
  to `OPENVOX_SHUTDOWN_GRACE_SECONDS` to finish.
