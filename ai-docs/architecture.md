# Architecture (0.2.0)

## Flow

```
                     ┌──────────────── kaltsit.pipeline.Pipeline ────────────────┐
 mic                 │  run()  -> run_once() -> respond_text()                  │
  │                  │      │            │                    │                 │
  ▼                  ▼      │            ▼                    ▼                 │
sounddevice ── Microphone ──┘   WhisperSTT              KaltsitAgent             │
 (capture.py)      │             (stt/whisper.py)          │                    │
                   │                 │                     ▼                    │
                   │                 │              Brain.generate(messages)    │
                   │                 │         gemma | claude | openrouter      │
                   │                 │                     │                    │
                   ▼                 ▼                     ▼                    │
              SpeechSegmenter   np.float32 text        reply : str             │
              (audio/vad.py,          │                  │                    │
               pure)                  │                  ▼                    │
                                      │            QwenTTS.stream()           │
                                      │            tts/stream.py split         │
                                      │            + producer thread           │
                                      │                  │                    │
                                      └──────────────────┴──► Speaker.play()   │
                                                                 (playback.py)│
                     └──────────────────────────────────────────────────────────┘
```

## Turn lifecycle (`pipeline.run_once`)

1. `mic.record()` → `np.float32` 1-D at `audio.sample_rate`, VAD-trimmed; empty if
   no speech within `idle_timeout`.
2. Guard: empty → log "Didn't catch that", return. Shorter than
   `min_speech_duration` → log "Too short", return.
3. `stt.transcribe(audio, sample_rate)` → text; empty → log and return.
4. `agent.respond(text)` → reply; raises `ProviderError` on empty/None reply
   without recording the turn.
5. `tts.stream(reply)` yields `(audio, sr)` per sentence; `speaker.play` blocks
   per sentence. Playback is the loop's pacing mechanism.

Errors: `run()` catches `KaltsitError` at `warning` (details at `debug`) and any
other `Exception` with `log.exception` (full traceback), then continues.
`--strict` re-raises instead. `KeyboardInterrupt`/SIGTERM exits cleanly.

## Seams (why the structure holds)

| Seam | Interface | Implementations |
|---|---|---|
| `Mic` | `record() -> array` | `audio.capture.Microphone`; fakes in tests |
| `Stt` | `transcribe(audio, sampling_rate) -> str` | `stt.whisper.WhisperSTT` |
| `Tts` | `stream(text) -> Iterable[(audio, sr)]` | `tts.qwen.QwenTTS` |
| `Speaker` | `play(audio, sr) -> None` | `audio.playback.Speaker` |
| `Brain` | `generate(messages) -> str` (`Protocol`) | `brain.{gemma,claude,openrouter}` |

`Pipeline` only knows the protocols, so it is driven by fakes in
`tests/unit/test_pipeline.py` with no hardware.

## Brain stack

```
KaltsitAgent            owns memory + validation
  ├─ system_prompt      brain/persona.py  (PERSONA + MEMORY_INSTRUCTION)
  ├─ ConversationMemory brain/memory.py   bounded turns AND chars
  └─ Brain              provider module
```

- Messages sent: `[system] + memory.messages() + [user]`. History is real
  `user`/`assistant` turns, not prose in the system prompt.
- A turn is recorded **only** after a non-empty reply. Failed turns don't pollute
  memory.
- `ConversationMemory` drops oldest turns beyond `max_turns` and beyond
  `max_chars` (keeping at least one). Unbounded growth is impossible.

## Provider registry

`brain/providers.py` maps name → class in one module (no dynamic imports, since
the `api/` transports are import-light):

| `BRAIN_CLIENT` | Adapter (`brain/`) | Transport (`api/`) | Auth |
|---|---|---|---|
| `gemma` (default) | `gemma.py` | `api/gemma/client.py` → urllib POST | optional `GEMMA_API_KEY` |
| `claude` | `claude.py` | `api/claude/client.py` → anthropic SDK | `CLAUDE_API_KEY` (required) |
| `openrouter` | `openrouter.py` | `api/openrouter/client.py` → openrouter SDK | `OPEN_ROUTER_API_KEY` |

Registry and `config.BRAIN_PROVIDERS` are asserted equal at import time.
Only the selected provider is constructed, so its credentials are the only ones
required.

### Two layers, strictly

```
brain/providers.py  GemmaBrain / ClaudeBrain / OpenRouterBrain + registry
   │                (build_system + conversation, call client)
   ▼
   ▼
api/claude/client.py  ClaudeClient.complete(messages, system=, model=, max_tokens=)
                      -> anthropic messages.create -> api.types.Completion(text, model, finish_reason)
```

- `api/` owns: URL/base_url, credentials, timeouts, retries, the SDK/HTTP call,
  response parsing, SDK exception → `ProviderError` translation.
- `brain/` owns: persona/`split_system`, message roles, memory, provider choice.
- `api.types.Completion` is the only object that crosses the boundary — no SDK
  types leak upward, so `brain/` never imports `anthropic` or `openrouter`.
- Each api client accepts an injected ``client`` (Claude/OpenRouter) so tests can
  pass a fake SDK; the Gemma client's `build_payload`/`build_headers`/
  `parse_response` need no HTTP at all, and `complete()` is tested against a
  throwaway localhost server.
- Consequence: `brain/<provider>.py` is ~20 lines and adding a provider means one
  `api/` transport + one thin adapter + one registry row.

Every transport is sync — Gemma posts with stdlib `urllib`, Claude/OpenRouter use
their blocking SDKs — so all brains expose the same `generate(messages)`.


## Concurrency

- Main thread: everything; blocks on `sd.wait()` and model calls.
- One daemon **TTS producer thread** per `tts.stream()` call, feeding a
  `Queue(maxsize=1)`. The consumer sets a cancel event in `finally`, so aborting
  playback (exception, Ctrl-C) terminates the producer instead of leaking it.
- No parallelism between STT/LLM/playback. TTS synthesis overlaps playback only.

## Speech follows the same split

```
tts/qwen.py        manifest -> prompt, sentence splitting, pipelining
   │
   ▼
api/qwen_tts/client.py   create_prompt(ref_audio, ref_text, x_vector_only_mode)
                         generate(text, language=, prompt=) -> (audio, sample_rate)

stt/whisper.py     config -> client, nothing else
   │
   ▼
api/whisper/client.py    transcribe(array_or_path, sampling_rate) -> str
```

| Concern | Owner |
|---|---|
| model id, device, dtype, model loading | `api/*/client.py` (via `device.py`) |
| payload shape / `{"raw", "sampling_rate"}` | `api/whisper` |
| output normalization (list / ndarray / torch.Tensor) | `api/qwen_tts.to_audio` |
| empty input, missing file, model error → `TranscriptionError`/`ConfigError`/`SynthesisError` | `api/*` |
| manifest parsing + missing-clip reporting | `tts/voice.py` (pure) |
| sentence splitting, overlap, pipelining | `tts/stream.py` (pure) |
| wiring config → client → prompt | `tts/qwen.py`, `stt/whisper.py` |

The TTS adapter validates the manifest **before** constructing the client, so a
bad path fails instantly instead of after a multi-GB download.

## Dependency layers

Core install has no ML stack: `numpy`, `sounddevice`, `soundfile` (plus the LLM
SDKs). That covers `kaltsit --text` (remote brain) and mic/speaker plumbing.

| Extra | Contents | Needed for |
|---|---|---|
| `local` | torch, transformers, accelerate, qwen-tts | Whisper STT + Qwen3-TTS (voice loop) |
| `dev` | pytest, ruff, pyright, pyinstaller | tooling |

Combine explicitly (`--extra local --extra dev`); there is no `all` aggregate
because a self-referential extra makes pip resolve an unpublished package name.
The `anthropic` and `openrouter` SDKs are not declared as extras or core deps —
install the one you use (`uv pip install anthropic`); the adapter imports it
lazily, so a missing SDK only fails when that provider is constructed.

Gemma needs no extra (stdlib HTTP). All optional imports go through
All optional imports are plain `import` statements placed inside the constructor
or method that needs them, so a missing package raises a standard
`ModuleNotFoundError` only when that provider is actually constructed (never at
import time).

`uv sync` resolves all extras into `uv.lock` but installs only the requested ones;
`uv sync --extra local --extra dev` is the full voice setup, plus
`uv pip install anthropic` if you want the Claude brain.

Import rules: core deps (`numpy`, `soundfile`, `sounddevice`) are
ordinary module-level imports. Optional extras (`torch`, `transformers`,
`qwen_tts`, `anthropic`, `openrouter`) are imported with plain `import` inside
the constructor/method that uses them.

## Config precedence

One declarative table, `SETTINGS` in `config.py`, holds every setting:
`(section, key, env name, default, kind, aliases, secret)`. Everything else is
derived from it — including `config.toml`, `.env.example`, and `--print-config`.

```
process environment  >  .env  >  config.toml  >  SETTINGS defaults
```

- `config.toml` (repo root, generated by `make config`) — human-editable
  overrides, each key annotated with its env var. Never contains secrets.
- `.env.example` (generated) — copy to `.env` to override anything.
- `KALTSIT_CONFIG` or `--config PATH` selects another file.
- Relative paths in the file resolve against `PROJECT_ROOT`.
- Unknown sections/keys and secrets in the file are hard `ConfigError`s, so typos
  don't silently do nothing.
- `Config.from_env(env, load_env_file=False, load_config_file=False)` is the
  hermetic form used by tests; `default_config()` is defaults-only.

Drift is prevented by tests: the committed `config.toml` and `.env.example` must
equal `render_toml()` / `render_env_example()`, and every dataclass field must
have exactly one `SETTINGS` row.


## Assets

`assets/voice/<name>/manifest.json` lists reference clips (`audio` path +
`text`) and `x_vector_only_mode`. Paths are resolved relative to the manifest if
not absolute; missing files raise `ConfigError` listing every bad path. This
replaces the commented-out reference list that used to live in code.
