# Gotchas (0.2.0)

## 1. Keep the pure core pure

These modules must import with the standard library alone:

```
config.py  errors.py  pipeline.py  device.py?
audio/vad.py  tts/stream.py
brain/{base,persona,memory,agent,providers}.py
```

`device.py` imports torch lazily, so it is safe. If you add a top-level
`import torch`/`transformers`/`anthropic`/`sounddevice` to
any of those, `make test` breaks on a clean machine and the test seam dies.
Import heavy deps inside `__init__` or the function that needs them.

Also: `audio/__init__.py`, `stt/__init__.py`, `tts/__init__.py`,
`brain/__init__.py` must stay import-free for the same reason.

## 2. `PYTHONPATH=src` only for source checkouts

Installed (`pip install -e .`) → `python -m kaltsit` / `kaltsit` just work.
Without installing → `PYTHONPATH=src python3 -m kaltsit`. The makefile sets it.
Tests bootstrap `sys.path` themselves via `tests/__init__.py` and `conftest.py`.

Never reintroduce `from src.services...` or `from services...`.

## 3. Configuration: one table, three surfaces

`config.py::SETTINGS` is the only source of defaults and the only place that
knows env var names. From it:

- `config.toml` (generated) — editable overrides, `# env: KEY` on every line.
- `.env.example` (generated) — every override.
- `kaltsit --print-config` — effective values, secrets masked.

Precedence: process env > `.env` > `config.toml` > defaults. `KALTSIT_CONFIG` or
`--config` picks another file.

Adding a setting: one `Setting(...)` row → `make config` → wire the value in the
consumer. Do **not** add a default to the dataclass; a test asserts every
dataclass field has exactly one row, and another asserts the committed
`config.toml`/`.env.example` match the renderers. If you edit `config.toml` by
hand and then change `SETTINGS`, `make config` overwrites it — treat the file as
generated-but-editable.

Secrets are env-only: `secret=True` rows are omitted from `config.toml`, and a
non-empty secret key in the file is a hard error.

## 4. Only the selected provider is built

`build_brain` imports the provider module lazily and constructs one client. So
`BRAIN_ENGINE=gemma` needs no Anthropic/OpenRouter keys. If you add an engine,
add one row to `_PROVIDERS`; an assert keeps it equal to
`config.BRAIN_PROVIDERS`.

## 5. `--text` is the fast path

`kaltsit --text "hi"` never imports sounddevice and never opens a mic. Use it to
verify credentials and the endpoint. If it works but `make run` doesn't, the
problem is in audio or in the engine you registered.

## 6. Speech engines are registries

`stt/ENGINES` and `tts/ENGINES` both hold `elevenlabs`. `build_stt`/`build_tts`
raise `ConfigError("no stt engine registered: ...")` before anything heavy loads,
so a missing adapter fails at startup with a pointer to both places to register
it. Do not add an `if engine == ...` branch; register a factory instead.

## 6b. OpenCode Go needs two headers

A generic urllib `User-Agent` gets a Cloudflare **403 / error code 1010**, and a
missing `x-opencode-session` gets **400 MissingSessionID** — Go refuses to route
without it. The transport sets both (`ChatCompletionsClient` UA, `OpenCodeClient`
session id). Same key works for `/inference` and `/inference/go`.

## 6c. Audio device pinning

`AUDIO_INPUT_DEVICE` / `AUDIO_OUTPUT_DEVICE` take an ALSA `hw:` name or a PortAudio
index; empty means the system default. Two hardware facts on Linux:

- Raw `hw:` devices only accept their native rate (48 kHz/44.1 kHz) — a 16 kHz
  InputStream fails with `PaErrorCode -9997`. The code opens at the device's rate
  and resamples, so this is handled, not a config concern.
- `sd.play(device=<PulseAudio plugin name>)` deadlocks, so Pulse source/sink
  names (`alsa_output.*`, `alsa_input.*`) are rejected with `ConfigError`. Use the
  `hw:` name or leave the key empty.

## 7. Device selection

`detect_device(preferred)` → `preferred` → `cuda:0` if `torch.cuda.is_available()`
→ `cpu`. TTS downgrades dtype to `float32` on CPU; `bfloat16` on CPU is invalid
for these ops. Override with `STT_DEVICE` / `TTS_DEVICE`.

## 8. TTS thread cancellation is load-bearing

`tts/stream.py::pipeline` sets a cancel event and joins the producer in
`finally`. If you rewrite it, preserve that or you reintroduce the thread leak
(one thread per aborted turn; `main.py` used to catch-and-continue forever).
`tests/unit/test_stream.py::test_consumer_abort_does_not_hang` guards it.

## 9. Sentence splitting changed

`SENTENCE_BOUNDARY` is `(?<=[.。．！？!?…])\s*|\n+`. Note the **ASCII period is
explicitly in the class** — dropping it silently stops English splitting, which
is exactly the bug the first test caught. Add terminators to the class, not
outside it.

## 10. Memory is bounded, and failures don't count

`ConversationMemory` keeps at most `max_turns` turns and `max_chars` chars,
dropping oldest (always keeping one). A turn is added only after a non-empty
reply, so a provider failure doesn't poison history. `agent.reset()` clears it.

## 11. Error policy

- Provider/audio/config failures raise `KaltsitError` subclasses with actionable
  messages.
- `Pipeline.run()` logs `KaltsitError` at warning (details at debug, so use `-v`)
  and anything else via `log.exception` with a traceback, then continues.
- `--strict` re-raises. Use it when debugging instead of reading logs.
- Do not add a bare `except Exception: pass` anywhere.

## 12. SIGTERM is turned into KeyboardInterrupt

`cli._install_sigterm_handler` raises `KeyboardInterrupt` so a killed process
still unwinds out of `sd.wait()` / `InputStream`. It is a no-op outside the main
thread (tests).

## 13. Tests run in the uv venv

`make test` prefers `.venv/bin/python`, so the unit suite sees the core deps
(numpy/soundfile/sounddevice) but not the `local` extra. If you delete
`.venv`, running the suite with a bare system interpreter will fail on
`test_api_*` imports — use `uv sync` first. Nothing in the suite needs torch,
models, network, or API keys.

## 14. Git state

- `Recording.wav`, `output.wav`, `Recording.wav:Zone.Identifier` are still
  tracked despite `*.wav` (committed before the rule). `git rm --cached` keeps
  the files on disk.
- `kaltsit.spec` was removed from tracking; `make build` regenerates it into
  `build/`.
- `ai-docs/` is ignored on purpose. Never `git add -f` it.
- `data/` is ignored; put recordings and caches there, never in the root.

## 16. Transport vs semantics (`api/` vs adapters)

- `api/<name>/client.py` owns URL/credentials/timeouts/retries/SDK or model calls,
  **model loading**, device/dtype choice, and **response parsing**; it returns plain
  data (`Completion`, `str`, `(audio, sr)`) and raises the relevant
  `KaltsitError` subclass.
- Adapters (`brain/<provider>.py`, your `stt`/`tts` engines) own message or
  manifest shaping and are ~20 lines: build args, call client, return plain data.
- Never import `anthropic`/`openrouter`/`torch` in an adapter;
  never import `persona`/`memory`/`split_sentences`/`voice` in `api/`.
- API clients take injectable collaborators (`client=`, `pipeline=`, `model=`,
  `normalize=`) precisely so unit tests can exercise forwarding and parsing with
  fakes — keep it that way; don't touch real network/models in tests.
- `api/` and `brain/` package `__init__` files stay import-free so the pure-core
  rule still holds. `tts/voice.py` is pure stdlib and validates manifests *without*
  importing torch.

## 18. Optional dependencies and extras

Core install has **no** torch/transformers/ML stack by design: only `numpy`,
`sounddevice`, `soundfile`. So `kaltsit --text` works everywhere; the
voice loop needs an engine you register.

- `elevenlabs` → the bundled TTS engine's SDK
- `dev` → pytest/ruff/pyright/pyinstaller
- Credentials: `STT_API_KEY` / `TTS_API_KEY` are the engine-agnostic secrets; a new
  adapter reads `config.api_key` (STT engines: `stt.require_api_key(config)`).
- Provider SDKs (`anthropic`, `openrouter`) are **not** extras or core deps;
  install the one you use (`uv pip install anthropic`, gemma needs none).
- There is no `local` extra: a speech engine brings its own dependencies when you
  register one (add an extra here at that point).
- No `all`: combine extras explicitly (`--extra dev`).
- `uv sync` installs only what you ask for; `uv.lock` resolves everything.

Rules:
- Never `import torch`/`transformers`/`anthropic`/`openrouter` at module scope.
  Import them inside the `__init__` or method that needs them; a missing package
  then raises `ModuleNotFoundError` only when used.
- Core deps (`numpy`, `soundfile`, `sounddevice`) are normal top-level
  imports.
- Tests must keep passing with only the core installed; if you add a test that
  needs a speech model, it belongs behind `KALTSIT_SLOW` or an injected fake.

## 19. PyInstaller specifics

Entry is `src/kaltsit/__main__.py`. Whatever engine you bundle may need
`--collect-all` and hidden imports; the first `make build` will show what is
missing. Models are downloaded at runtime, not bundled.
