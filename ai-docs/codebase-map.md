# Codebase map (0.2.0)

## Root

| File | Notes |
|---|---|
| `pyproject.toml` | valid TOML; src-layout; `kaltsit = "kaltsit.cli:main"`; `requires-python>=3.12`; `.python-version` pins 3.12; core deps (numpy/sounddevice/soundfile only); extras `elevenlabs`/`dev`; brain SDKs undeclared; ruff+pyright+pytest config |
| `.python-version` | `3.12` — the interpreter uv uses for this repo |
| `uv.lock` | locked resolution (38 packages) for 3.12; commit it |
| `config.toml` | **generated** from `SETTINGS`; all non-secret settings with `# env: KEY` annotations; committed, editable |
| `.env.example` | **generated**; every env var; committed; `.env` is ignored |
| `makefile` | `run`, `run-stag`, `text`, `once`, `build`, `test`, `lint`, `typecheck`, `config`, `clean` |
| `README.md` | setup, run, env table, layout |
| `CLAUDE.md` | agent guidance mirroring these docs, committed |
| `.env.example` | all env vars with defaults (committed; `.env` ignored) |
| `data/` | gitignored local recordings/caches |

## `src/kaltsit/`

### `__init__.py`
`__version__ = "0.2.0"`. Nothing else.

### `__main__.py`
Calls `cli.main()`. This is the PyInstaller entry point.

### `cli.py`
`build_parser()`, `configure_logging(verbose, level)`,
`_install_sigterm_handler()`, `main(argv) -> int`.
- `--engine`, `--text`, `--once`, `--strict`, `-v/--verbose`, `--version`.
- `--text` builds only the brain (no mic/TTS) → fast provider check.
- Heavy imports (`Microphone`, `Speaker`, your engine modules) happen inside the
  voice branch only.
- Exit codes: 0 ok, 1 runtime/startup failure, 2 config error.

### `pipeline.py`
`Mic`/`Stt`/`Tts`/`Speaker` Protocols; `class Pipeline`:
- `respond_text(text)` — one brain turn, no audio.
- `run_once()` — capture → guards → transcribe → respond → speak; returns reply.
- `run()` — infinite loop with the error policy above.
- Constants: none; the short-utterance threshold is `config.audio.min_speech_duration`.

### `config.py`
`PROJECT_ROOT`, `DEFAULT_CONFIG_PATH`, `CONFIG_PATH_ENV`, `BRAIN_ENGINES`,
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
Secrets (`BRAIN_API_KEY`, `STT_API_KEY`, `TTS_API_KEY`) are env-only.

### `errors.py`
`KaltsitError`, `ConfigError`, `ProviderError`, `AudioError`,
`TranscriptionError`, `SynthesisError`.

### `device.py`
`detect_device(preferred="")` (lazy torch import), `is_cuda(device)`.

## `src/kaltsit/audio/`

`__init__.py` deliberately imports nothing (keeps `vad` importable without numpy).

| Module | Symbols |
|---|---|
| `vad.py` | `VadConfig` (required fields), `SpeechSegmenter` with `rms()` static, `feed(chunk) -> stop`, `chunks`, `speech_detected`, `stopped`, `last_level`, `duration`. Pure stdlib. |
| `capture.py` | `Microphone(AudioConfig)`, `record() -> np.ndarray`. Resolves `AUDIO_INPUT_DEVICE`, opens the stream at *that device's* native rate and resamples chunks down to `sample_rate` (raw ALSA rejects 16 kHz), applies warmup, feeds the segmenter, raises `AudioError` on PortAudio failure. |
| `playback.py` | `Speaker(output_device="")` — resolves the device, refuses PulseAudio plugin names (`ConfigError`, they deadlock `sd.play`), resamples the buffer to the device's native rate, then `play(audio, sample_rate)`; raises `AudioError`. |
| `devices.py` | `resolve_device(value)`, `device_info`, `device_rate`, `resample(audio, src, dst)` (linear), `describe_device(kind, device=None, *, query=None, hostapis=None)` -> `name [api, index N, 48000 Hz, 2 ch]` (or `unavailable (...)` / `(system default)`). Pure stdlib; `sounddevice` imported lazily so it stays testable without PortAudio. |

VAD semantics: `idle_timeout` bounds waiting for speech to *start*;
`max_speech_duration` bounds recording *after* it starts. Trailing silence is
included in the returned audio. Both caps were conflated in 0.1.x.

## `src/kaltsit/stt/`

`__init__.py`: `ENGINES = {"elevenlabs": ElevenLabsStt}` (asserted against
`STT_ENGINES`), `build_stt(config, engine=None) -> Any`, and `require_api_key(config)`
for API-backed engines (delegates to `config.require_api_key()`, i.e. `STT_API_KEY`).
An engine is any object with `transcribe(audio, sampling_rate=16000) -> str`.

| Module | Symbols |
|---|---|
| `elevenlabs.py` | `ElevenLabsStt(SttConfig)` — requires `STT_API_KEY`, builds `ElevenLabsSttClient(config.require_api_key(), model=config.model)`, delegates `transcribe` |

## `src/kaltsit/tts/`

`__init__.py`: `ENGINES = {"elevenlabs": ElevenLabsTTS}` (asserted against
`TTS_ENGINES`) and `build_tts(config, engine=None) -> Any`. An engine is any
object with `stream(text) -> Iterable[(audio, sample_rate)]`.

| Module | Symbols |
|---|---|
| `elevenlabs.py` | `ElevenLabsTTS(TtsConfig)` — requires `TTS_API_KEY` (`config.api_key`) + `TTS_VOICE_ID` (`config.voice_id`) — engine-agnostic slot keys, plus `config.model` (both named in `ConfigError`), builds `ElevenLabsClient`, `synthesize(text)` delegates, `stream(text)` = `split_sentences` + `stream_audio` |
| `stream.py` | `SENTENCE_BOUNDARY` (`[.。．！？!?…]` and newlines), `split_sentences(text)`, `pipeline(generator_fn, queue_size=1)` (cancellable producer thread), `stream_audio(sentences, synthesize, *, pipelined=True)`. Pure stdlib |

## `src/kaltsit/api/`

Transport only: one request per method, returns `api.types.Completion`, no
config/persona knowledge. Empty `__init__.py` at the package level (so importing
`kaltsit.api` needs no third-party packages); each subpackage exports its client.

| Module | Symbols |
|---|---|
| `types.py` | `Completion(text, model=None, finish_reason=None)` — the only type crossing into `brain/` |
| `claude/client.py` | `ClaudeClient(api_key, *, timeout=60, max_retries=2, client=None)`; `complete(messages, *, system, model, max_tokens)`. Joins text blocks, raises on no-text-block, wraps SDK errors in `ProviderError`. SDK imported in `__init__`; `client` injectable for tests |
| `openrouter/client.py` | `OpenRouterClient(api_key, *, client=None)`; `complete(messages, *, model)`. Validates choices/message, wraps errors |
| `elevenlabs/stt.py` | `ElevenLabsSttClient(api_key, *, model="scribe_v1", timeout=60, client=None)`; `transcribe(array, sampling_rate) -> str` (empty array → `""`); module-level `to_wav_bytes(audio, sample_rate)` writes 16-bit mono WAV via soundfile; uploads `("audio.wav", bytes)` to `speech_to_text.convert(model_id=…)`; failures → `TranscriptionError` with status/body |
| `elevenlabs/client.py` | `ElevenLabsClient(api_key, *, output_format="pcm_24000", timeout=60, client=None)`; `synthesize(text, *, voice_id, model_id) -> (float32 array, sample_rate)`; module-level `to_audio(bytes)` and `sample_rate(fmt)`. SDK imported lazily, injectable for tests; failures → `SynthesisError` (status + body when the SDK reports one) |
| `chat_completions/client.py` | `ChatCompletionsClient(base_url, *, api_key="", model="", timeout=60)`; `build_headers()`, `build_payload(messages)`, `parse_response(data)`, `complete(messages)` — one stdlib `urllib` POST; accepts a base with or without `/v1`; `label`/`hint` class attrs shape the error text; always sends `User-Agent: kaltsit-ai-agent/<version>` (a generic urllib UA gets Cloudflare 1010 from gateways) |
| `opencode/client.py` | `OpenCodeClient` = the shared transport with `label="opencode"`, base `https://opencode.ai/inference` (pay-as-you-go) or `.../inference/go` (Go), plus a per-instance `x-opencode-session` header — Go answers HTTP 400 `MissingSessionID` without it |
| `gemma/client.py` | `GemmaClient` = the shared transport with `label="gemma"` and the ngrok hint; `build_headers()`, `build_payload(messages)`, `parse_response(data)` (static), `complete(messages)` — one stdlib `urllib` POST (`HTTPError` → `ProviderError` with status + body; any other failure names `BRAIN_BASE_URL`) |

Conventions: SDK/HTTP imports are inside `__init__`/methods; auth is explicit;
every failure surfaces as `ProviderError`; no logging of secrets.

## `src/kaltsit/brain/`

Semantics only. Every provider file here is a thin adapter over `api/`:
build arguments → call client → return `completion.text`.

| Module | Symbols |
|---|---|
| `base.py` | `Message` TypedDict, `split_system(messages) -> (system, conversation)`, `Brain` Protocol (`name`, `generate(messages)`) |
| `persona.py` | `PERSONA`, `MEMORY_INSTRUCTION`, `build_system_prompt()` |
| `memory.py` | `ConversationMemory(max_turns)`; `add`, `messages`, `reset`, `char_count`, `__len__` |
| `topics.py` | `TopicStore(path)` — FTS5 table `topics(title, summary, t0, t1)` in `data/memory.db`; `add()`, `search(text, limit)` by bm25, `count()`. `match_query()` quotes words so punctuation never breaks MATCH. |
| `knowledge.py` | `FactStore(path)` — FTS5 table `facts(subject, content, created_at, supersedes)` in the same `data/memory.db`; `remember(subject, content)` supersedes that subject's head; `search()` returns chain heads only. |
| `prompts.py` | Every prompt the brain uses — `PERSONA`, `MEMORY_NOTE`, `TOOL_RULES`, `TOOL_FORCE`, `SUMMARY`, `VOICE_STYLE`, `CHAT_STYLE`, `FALLBACK_SYSTEM` — plus `PROMPTS`, `SOURCE_PROMPTS` (`voice`/`chat` → style prompt), `get(name)`, `FILE_NAMES` and `PromptSet(directory)`: a file in `KALTSIT_CONFIG_DIR` (default `config/`) overrides the built-in, a missing file is fine, an empty one raises `ConfigError`. Loaded once at startup; the sources are logged. |
| `toolbox.py` | `INSTRUCTIONS` (separate prompt block) and six tools: readers `search_facts`/`read_fact`/`search_topics`/`read_topic`, writers `save_fact` (add-or-supersede) and `save_topic` (create or rewrite by id). `Toolbox(topics, facts).call(name, arguments)` always returns text and never raises at the model. |
| `chat_bridge.py` | Transport-agnostic chat rules: `split_message(text, limit=2000)` cuts on paragraph/line/word boundaries, and `ChatBridge(agent, DiscordConfig)` decides `accepts(author_id, is_bot, channel_id, is_dm)` — DMs always, guild channels only when `DISCORD_CHANNEL_ID` matches, allowlist enforced everywhere — then returns reply chunks from `respond(source="chat")`. |
| `discord_voice.py` | `pcm_for_discord(audio, rate)` converts the TTS float32 mono output to Discord's 48 kHz/16-bit/stereo PCM, and `DiscordVoice(tts, channel_id)` joins one channel, renders through `tts.stream`, loads `libopus.so.0` if needed and plays with `PCMAudio`. Speaking only: receiving needs a library discord.py does not provide. |
| `discord_bot.py` | `build_client(config)` wires a `ChatBridge` to discord.py (imported inside the function so other paths stay light) and runs the brain call in a thread under a typing indicator; `run(config)` is the `--discord` entry point. |
| `compact.py` | `PROMPT` (the summary prompt), `summarize(brain, turns, previous=None)` → one paragraph or None on failure, `compact(brain, store, keep_turns=8)` → summarize, archive the old turns plus the superseded summary, rewrite the file as `[summary] + keep`. No topic/fact extraction: the brain saves those through its tools. |
| `store.py` | `TurnStore(path)` — append-only JSONL, one line per turn `{ts, role, text}`; a `summary` record sits at the head of the active file (`summary()`, `replace(turns, summary=…)`), and `archive(turns, summary=…)` writes superseded turns and summaries to `memory-archive.jsonl`. `append()` never raises (logs a warning on OSError). `TurnSink` Protocol lets tests pass a fake. |
| `agent.py` | prompt = persona + tool instructions + recent turns, with code-side recall (`facts.search` + one topic summary) **only** when tools are `off`; `respond(text, source="chat")` picks the `voice` or `chat` style block, rejecting unknown sources; `_run()` is a capped tool loop when `BRAIN_TOOLS` is not `off`; `_maybe_compact()` fires when the active file passes `MEMORY_SUMMARY_AT_CHARS` and folds everything but the last `MEMORY_KEEP_TURNS` into one summary paragraph. | `KaltsitAgent(brain, memory=None, system_prompt=None)`; `respond(text)`, `reset()`, `use_memory`; rejects empty input/reply |
| `providers.py` | `GemmaBrain`, `ClaudeBrain`, `OpenRouterBrain`, `OpenCodeBrain`, `ENGINES` registry, `DEFAULT_MODELS`/`DEFAULT_BASE_URLS`, `build_brain(config, engine=None)`, `build_agent(config, engine=None)`. Each adapter is ~15 lines; asserts registry == `BRAIN_ENGINES` |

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
| `unit/test_providers.py` | registry matches config, default provider builds, unknown provider, missing credentials, memory wiring |
| `unit/test_brain_base.py` | `split_system` shaping and copying |
| `unit/test_api_claude.py` | request forwarding, block joining, no-text/error wrapping |
| `unit/test_api_openrouter.py` | forwarding, empty choices/message, error wrapping |
| `unit/test_api_gemma.py` | URL/headers/payload construction, response parsing |
| `unit/test_api_elevenlabs.py` | SDK kwargs, PCM decoding, empty/voice guards, API error status |
| `unit/test_tts_elevenlabs.py` | adapter registration, key/voice validation, sentence order |
| `unit/test_api_elevenlabs_stt.py` | WAV header/rate, model + file kwargs, empty audio, API error status |
| `unit/test_stt_elevenlabs.py` | adapter registration, key guard, model wiring, `build_stt` config |

Unit suite: 149 tests; needs core deps only (no torch/models/network/keys).
