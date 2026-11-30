# Codebase map (0.2.0)

## Root

| File | Notes |
|---|---|
| `pyproject.toml` | valid TOML; src-layout; `kaltsit = "kaltsit.cli:main"`; `requires-python>=3.12`; `.python-version` pins 3.12; core deps only (aiohttp/numpy/sounddevice/soundfile); extras `local`/`claude`/`openrouter`/`dev`; ruff+pyright+pytest config |
| `.python-version` | `3.12` — the interpreter uv uses for this repo |
| `uv.lock` | locked resolution (141 packages) for 3.12; commit it |
| `config.toml` | **generated** from `SETTINGS`; all non-secret settings with `# env: KEY` annotations; committed, editable |
| `.env.example` | **generated**; every env var; committed; `.env` is ignored |
| `makefile` | `run`, `run-stag`, `text`, `once`, `smoke`, `build`, `test`, `lint`, `typecheck`, `clean` |
| `README.md` | setup, run, env table, layout |
| `CLAUDE.md` | agent guidance mirroring these docs, committed |
| `.env.example` | all env vars with defaults (committed; `.env` ignored) |
| `assets/voice/kaltsit/` | `manifest.json` + README (voice clone references) |
| `scripts/smoke.py` | text-only smoke test, no audio |
| `data/` | gitignored local recordings/caches |

## `src/kaltsit/`

### `__init__.py`
`__version__ = "0.2.0"`. Nothing else.

### `__main__.py`
Calls `cli.main()`. This is the PyInstaller entry point.

### `cli.py`
`build_parser()`, `configure_logging(verbose, level)`,
`_install_sigterm_handler()`, `main(argv) -> int`.
- `--provider`, `--text`, `--once`, `--strict`, `-v/--verbose`, `--version`.
- `--text` builds only the brain (no mic/TTS) → fast provider check.
- Heavy imports (`Microphone`, `Speaker`, `WhisperSTT`, `QwenTTS`) happen inside
  the voice branch only.
- Exit codes: 0 ok, 1 runtime/startup failure, 2 config error.

### `pipeline.py`
`Mic`/`Stt`/`Tts`/`Speaker` Protocols; `class Pipeline`:
- `respond_text(text)` — one brain turn, no audio.
- `run_once()` — capture → guards → transcribe → respond → speak; returns reply.
- `run()` — infinite loop with the error policy above.
- Constants: none; the short-utterance threshold is `config.audio.min_speech_duration`.

### `config.py`
`PROJECT_ROOT`, `DEFAULT_CONFIG_PATH`, `CONFIG_PATH_ENV`, `BRAIN_PROVIDERS`,
`Setting`, `SETTINGS` (the reference table), `KINDS`, `DATA_SECTIONS`, `SECTIONS`.
- `Config` + `AudioConfig`/`SttConfig`/`TtsConfig`/`MemoryConfig`/`BrainConfig`
  (no field defaults — `SETTINGS` is the single source).
- `Config.from_env(env=None, *, load_env_file=True, load_config_file=True,
  config_path=None)`; `default_config()`.
- `load_config_toml(path)` (strict: unknown section/key and secrets rejected),
  `load_dotenv(path, environ)`.
- `render_toml()`, `render_env_example()`, `write_reference_files(dir)`,
  `describe(config)` (secrets masked).
- `python -m kaltsit.config --write` regenerates the reference files.

Precedence: process env > `.env` > `config.toml` > `SETTINGS` defaults.
Secrets (`CLAUDE_API_KEY`, `OPEN_ROUTER_API_KEY`, `GEMMA_API_KEY`) are env-only.

### `errors.py`
`KaltsitError`, `ConfigError`, `ProviderError`, `AudioError`,
`TranscriptionError`, `SynthesisError`.

### `device.py`
`detect_device(preferred="")` (lazy torch import), `is_cuda(device)`.

### `async_runner.py`
`run(coro)` on a lazily created, process-wide event loop; refuses to run inside
an already-running loop; closes the loop via `atexit`.

## `src/kaltsit/audio/`

`__init__.py` deliberately imports nothing (keeps `vad` importable without numpy).

| Module | Symbols |
|---|---|
| `vad.py` | `VadConfig` (required fields), `SpeechSegmenter` with `rms()` static, `feed(chunk) -> stop`, `chunks`, `speech_detected`, `stopped`, `last_level`, `duration`. Pure stdlib. |
| `capture.py` | `Microphone(AudioConfig)`, `record() -> np.ndarray`. Applies warmup, feeds the segmenter, logs level at debug, raises `AudioError` on PortAudio failure. |
| `playback.py` | `Speaker.play(audio, sample_rate)`; raises `AudioError`. |
| `io.py` | `read_wav`, `write_wav`, `to_wav_bytes`. |

VAD semantics: `idle_timeout` bounds waiting for speech to *start*;
`max_speech_duration` bounds recording *after* it starts. Trailing silence is
included in the returned audio. Both caps were conflated in 0.1.x.

## `src/kaltsit/stt/`

`__init__.py`: `ENGINES = {"whisper": WhisperSTT}` (asserted against `STT_ENGINES`
in config) and `build_stt(config, engine=None) -> Any`, which turns an unknown
name into `ConfigError` before any model loads. `whisper.py`: `WhisperSTT(SttConfig)` — a 3-method adapter
that constructs `WhisperClient(config.model_id, device=config.device)` and
delegates `transcribe(audio, sampling_rate)`. No model, device, dtype, payload or
error logic lives here.

## `src/kaltsit/tts/`

`__init__.py`: `ENGINES = {"qwen": QwenTTS}` (asserted against `TTS_ENGINES`) and
`build_tts(config, engine=None) -> Any`.

| Module | Symbols |
|---|---|
| `stream.py` | `SENTENCE_BOUNDARY` (`[.。．！？!?…]` and newlines), `split_sentences(text)`, `pipeline(generator_fn, queue_size=1)` (cancellable producer thread), `stream_audio(sentences, synthesize, *, pipelined=True)`. Pure stdlib |
| `voice.py` | `VoiceReference(audio, text)`, `VoicePrompt(references, x_vector_only_mode)`, `load_voice_prompt(manifest_path)`. Resolves relative paths, validates clips, raises `ConfigError` naming every missing file. Pure stdlib |
| `qwen.py` | `QwenTTS(TtsConfig)` — loads the manifest first, then `QwenTTSClient`, then `create_prompt(...)`; `synthesize(text)` delegates to `client.generate`; `stream(text)` = `split_sentences` + `stream_audio`. No torch, no model handling |

## `src/kaltsit/api/`

Transport only: one request per method, returns `api.types.Completion`, no
config/persona knowledge. Empty `__init__.py` at the package level (so importing
`kaltsit.api` needs no third-party packages); each subpackage exports its client.

| Module | Symbols |
|---|---|
| `types.py` | `Completion(text, model=None, finish_reason=None)` — the only type crossing into `brain/` |
| `claude/client.py` | `ClaudeClient(api_key, *, timeout=60, max_retries=2, client=None)`; `complete(messages, *, system, model, max_tokens)`. Joins text blocks, raises on no-text-block, wraps SDK errors in `ProviderError`. SDK imported in `__init__`; `client` injectable for tests |
| `openrouter/client.py` | `OpenRouterClient(api_key, *, client=None)`; `complete(messages, *, model)`. Validates choices/message, wraps errors |
| `gemma/client.py` | `GemmaClient(base_url, *, api_key="", model="", timeout=60)`; `build_headers()`, `build_payload(messages)`, `parse_response(data)` (static), `async acomplete(messages)`, `complete(messages)` sync bridge. aiohttp imported inside `acomplete` |
| `whisper/client.py` | `WhisperClient(model_id, *, device="", pipeline=None, torch_module=None)`; `transcribe(array_or_path, sampling_rate=16000) -> str`. Loads model/pipeline once; payload `{"raw", "sampling_rate"}`; empty array → `""`; missing file/model error → `TranscriptionError`. `pipeline`/`torch_module` injectable for tests |
| `qwen_tts/client.py` | `QwenTTSClient(model_id, *, device="", dtype="bfloat16", model=None, torch_module=None, normalize=None)`; `create_prompt(audio_paths, texts, *, x_vector_only_mode)`; `generate(text, *, language, prompt) -> (audio, sr)`; module-level `to_audio()` normalizes list/ndarray/torch.Tensor. Model/dtype errors → `SynthesisError`/`ConfigError` |

Conventions: SDK/HTTP imports are inside `__init__`/methods; auth is explicit;
every failure surfaces as `ProviderError`; no logging of secrets.

## `src/kaltsit/brain/`

Semantics only. Every provider file here is a thin adapter over `api/`:
build arguments → call client → return `completion.text`.

| Module | Symbols |
|---|---|
| `base.py` | `Message` TypedDict, `split_system(messages) -> (system, conversation)`, `Brain` Protocol (`name`, `generate(messages)`) |
| `persona.py` | `PERSONA`, `MEMORY_INSTRUCTION`, `build_system_prompt()` |
| `memory.py` | `ConversationMemory(max_turns, max_chars)`; `add`, `messages`, `reset`, `char_count`, `__len__` |
| `agent.py` | `KaltsitAgent(brain, memory=None, system_prompt=None)`; `respond(text)`, `reset()`, `use_memory`; rejects empty input/reply |
| `providers.py` | `GemmaBrain`, `ClaudeBrain`, `OpenRouterBrain`, `PROVIDERS` registry, `build_brain(config, provider=None)`, `build_agent(config, provider=None)`. One module because each adapter is ~15 lines; asserts registry == `BRAIN_PROVIDERS` |

## `tests/`

| Path | Coverage |
|---|---|
| `__init__.py` | inserts `src/` into `sys.path` (works for unittest and pytest) |
| `conftest.py` | same, for pytest |
| `unit/test_vad.py` | RMS, idle cap, silence run, max speech cap, trailing silence |
| `unit/test_stream.py` | sentence splitting (EN/JP/newline/ellipsis), ordering, exception relay, consumer-abort no-hang |
| `unit/test_memory.py` | turn cap, char cap, ordering, reset |
| `unit/test_agent.py` | prompt shape, history as turns, stripped input, empty/None reply, reset |
| `unit/test_pipeline.py` | full turn with fakes, empty/short audio, empty transcript, error propagation |
| `unit/test_config.py` | registry meta-checks, defaults, env/TOML precedence, validation, `.env`, generated-file drift, secret masking |
| `unit/test_providers.py` | registry matches config, default provider builds, unknown provider, missing credentials/SDK, memory wiring |
| `unit/test_providers.py` | registry matches config, default provider builds, unknown provider, missing credentials, memory wiring |
| `unit/test_brain_base.py` | `split_system` shaping and copying |
| `unit/test_api_claude.py` | request forwarding, block joining, no-text/error wrapping |
| `unit/test_api_openrouter.py` | forwarding, empty choices/message, error wrapping |
| `unit/test_api_gemma.py` | URL/headers/payload construction, response parsing |
| `unit/test_api_whisper.py` | payload shape, empty array, path passthrough, error wrapping |
| `unit/test_api_qwen_tts.py` | prompt creation, generation forwarding, empty/no-audio/errors |
| `unit/test_voice.py` | manifest parsing, relative paths, missing clips, invalid JSON |
| `integration/test_whisper.py` | opt-in (`KALTSIT_SLOW=1` + real wav) |

Unit suite: 149 tests; needs core deps only (no torch/models/network/keys).
