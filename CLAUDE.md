# CLAUDE.md

Guidance for AI agents working in this repository.

## Commands

```bash
# Run (loads .env + config.toml automatically; no PYTHONPATH needed if installed)
make run                    # voice loop
make once                   # one voice turn, verbose
make text PROMPT="hi"       # text-only brain turn: no mic, no TTS
PYTHONPATH=src python3 -m kaltsit --text "hi"

# Configuration
make config                 # regenerate .env.example from SETTINGS
make print-config           # effective config, secrets masked
kaltsit --config other.toml --print-config

# Install
pip install -e ".[dev]"

# Tests — core deps only, no models/hardware/keys required
make test                   # = python3 -m unittest discover -s tests -t .
pytest                      # also works

# Slow, model-backed integration test
KALTSIT_SLOW=1 KALTSIT_TEST_AUDIO=/path/clip.wav pytest -m slow

# Lint / types / build
make lint
make typecheck
make build
```

## Architecture

Pipeline: **mic → VAD → stt engine → brain → tts engine → speaker**. Only the
brain ships implementations; `stt` and `tts` are empty registries you fill with
your own adapter; both slots ship with ElevenLabs (no voice-clone machinery). Entry point is
`kaltsit.cli:main`; the turn loop is `kaltsit.pipeline.Pipeline`.

```
src/kaltsit/
├── cli.py          argparse + object wiring + logging. No business logic.
├── pipeline.py     run_once()/run(); mic, stt, agent, tts, speaker injected.
├── config.py       THE only os.environ reader; SETTINGS = all defaults + env names
├── errors.py       KaltsitError hierarchy: ConfigError, ProviderError, ...
├── api/            TRANSPORT ONLY: one call per client, plain data out
│   ├── types.py    Completion (text, model, finish_reason)
│   ├── chat_completions/ shared OpenAI-compatible client (label/hint)
│   ├── gemma/      GemmaClient         (urllib /v1/chat/completions)
│   ├── opencode/   OpenCodeClient      (Zen/Go, same transport)
│   ├── claude/     ClaudeClient        (anthropic messages.create)
│   └── openrouter/ OpenRouterClient    (openrouter chat.send)
├── audio/
│   ├── vad.py      SpeechSegmenter: pure RMS state machine, no numpy
│   ├── capture.py  Microphone (sounddevice.InputStream)
│   └── playback.py Speaker (sd.play + wait)
├── stt/__init__.py ENGINE registry (elevenlabs) + build_stt
├── stt/elevenlabs.py ElevenLabsStt: float32 utterance -> WAV -> Scribe
├── tts/__init__.py ENGINE registry (elevenlabs) + build_tts
├── tts/elevenlabs.py ElevenLabsTTS: sentences -> SDK -> float32 PCM
├── tts/stream.py   split_sentences + cancellable producer pipeline (pure)
└── brain/          SEMANTICS: prompts, memory, message shaping, provider choice
    ├── base.py     Brain Protocol + Message + split_system()
    ├── persona.py  persona + memory instruction strings
    ├── memory.py   ConversationMemory: bounded turns + chars
    ├── agent.py    KaltsitAgent = brain + memory + response validation
    ├── gemma.py / claude.py / openrouter.py   thin adapters over api/*
    ├── providers.py  Gemma/Claude/OpenRouter/OpenCode brains + registry
    └── (no per-provider files: each adapter is ~15 lines)
```

**Layering rule:** `api/` knows the SDK/model and the wire format; everything
above it knows the product. An adapter (`brain/*.py`, and your own `stt`/`tts`
engines) should be a handful of lines — build arguments, call the client,
return plain data. Anything about HTTP, auth, retries, timeouts, model loading,
device/dtype or response parsing belongs in `api/`; anything about persona,
history, message roles, manifests or sentence streaming belongs above it.



## Conventions (do not break these)

- **Config access**: read `config.py` / the injected `Config` object. Never call
  `os.getenv` elsewhere, never hardcode paths, model IDs, thresholds, or ports.
- **New setting**: add one row to `SETTINGS` in `config.py` (section, key, env
  name, default, kind), regenerate with `make config`, and wire the value through
  the consumer. Do not add defaults to the dataclasses — `SETTINGS` is the single
  source. Secrets get `secret=True` and never appear in `config.toml`.
- **Precedence**: process env > `.env` > optional `KALTSIT_CONFIG` TOML > `SETTINGS` defaults. A
  change that reads a file or env directly breaks the `--print-config` contract.
- **Imports**: the package is `kaltsit` (src layout). No `services.*` or
  `src.services.*` imports; no `PYTHONPATH` hacks in code.
- **Credentials are per slot, not per vendor**: `STT_API_KEY` / `TTS_API_KEY` are the
  engine-agnostic secrets (`stt.api_key`, `tts.api_key`); `brain` keeps one key per
  provider because three coexist.
- **Optional dependencies**: heavy packages are extras, never core. Provider SDKs
  (`anthropic`, `openrouter`) are not declared anywhere — install the one you use.
  `dev` = tooling; `elevenlabs` = the bundled TTS engine's SDK.
  Core must stay installable with no torch. Combine extras explicitly (there is
  no `all`). Import optional
  packages with plain imports **inside** the constructor or method that uses
  them (never at module scope); a missing SDK raises `ModuleNotFoundError` when
  that provider is constructed. Core deps (`numpy`, `soundfile`,
  `sounddevice`) are ordinary top-level imports.
- **Pure core stays pure**: `audio/vad.py`, `tts/stream.py`, `brain/memory.py`,
  `brain/agent.py`, `pipeline.py`, `config.py` must stay importable and testable
  with the standard library alone. Heavy deps (anthropic, sounddevice, and
  whatever a speech engine needs) are imported inside functions/constructors or
  by the modules that genuinely own them.
- **`tests/unit/` must never need a model, mic, network, or API key.** If a
  change breaks that, add a fake instead of downgrading the test.
- **One engine = one class + one row** in `brain/providers.py`, plus its
  transport under `api/<name>/`. Keep `ENGINES` and `config.BRAIN_ENGINES`
  in sync (there is an assert for it). Adapters are ~15 lines: shape messages,
  call the client, return `.text`.
- **Transport vs semantics**: network/SDK/model code goes in `api/<name>/`, one
  call per client method, returning plain data (`api.types.Completion`, `str`,
  `(audio, sample_rate)`). Adapters (`brain/<provider>.py`, and any `stt`/`tts`
  engine you register) stay thin: shaping + delegation. Never import an SDK or
  torch in an adapter; never put persona/history/streaming in `api/`.
- **Runtime data is data**: local recordings/caches go in `data/` (gitignored).
  Nothing binary in the root.
- **Errors**: raise a `KaltsitError` subclass with an actionable message. The
  turn loop logs `KaltsitError` at warning level and anything else with a full
  traceback; never swallow exceptions silently.
- **Logging**: `logging.getLogger(__name__)`. No bare `print` outside `cli.py`
  (for stdout results) and `scripts/`.

## Known limitations

- Python 3.12 (`.python-version`); do not rely on the system interpreter. Use
  `uv run ...` or the `.venv` created by `uv sync`.
- The default Gemma endpoint is a temporary ngrok tunnel; override
  `BRAIN_BASE_URL`.
- No barge-in: playback blocks the loop.
- No streaming from the LLM into TTS (each reply is fully generated first).
- Memory is per-process only; nothing persists across restarts.
