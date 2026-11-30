# ai-docs — AI context pack for `kaltsit`

Local-only docs for AI agents. **Gitignored** (`ai-docs/`). Not shipped.

Snapshot: version 0.2.0, 2026-10-30 — the restructure described below is complete.

## Read order

| File | Use when |
|---|---|
| `architecture.md` | runtime flow, seams, threading, config precedence |
| `codebase-map.md` | find the module/symbol that owns something |
| `gotchas.md` | before running, importing, refactoring, or adding a provider |
| `known-issues.md` | what is still broken / unverified |
| `glossary.md` | a term is unclear |

## Orientation

Voice assistant: **mic → VAD → Whisper → LLM → Qwen3-TTS → speaker**.
Package is `kaltsit` under `src/`. Entry point `kaltsit.cli:main`.

```
src/kaltsit/
├── cli.py            argparse + wiring + logging
├── pipeline.py       turn loop; all deps injected
├── config.py         the ONLY os.environ reader
├── errors.py         KaltsitError hierarchy
├── device.py         lazy torch device detection
├── async_runner.py   one persistent event loop
├── audio/            vad.py (pure), capture.py, playback.py, io.py
├── stt/whisper.py    model loaded once
├── tts/stream.py     pure splitting + cancellable pipeline
├── tts/qwen.py       voice clone from manifest
└── brain/            base/persona/memory/agent + providers.py (all three adapters)
```

## The one rule that keeps this clean

**The pure core must stay importable with the standard library alone:**
`config.py`, `errors.py`, `pipeline.py`, `audio/vad.py`, `tts/stream.py`,
`tts/voice.py`, `brain/base.py`, `brain/persona.py`, `brain/memory.py`,
`brain/agent.py`, `brain/providers.py`.

The adapters (`brain/*.py`, `stt/whisper.py`, `tts/qwen.py`) and the transports
(`api/*`) need only the core dependencies at import time: optional packages
(torch, transformers, qwen_tts, anthropic, openrouter) are imported lazily inside
the constructor that uses them.

Consequence: `make test` (153 unit tests) runs with the core install only — no
torch, no models, no network, no API keys. If you add a heavy or provider import
at module scope in one of those files, you break that and the seam rots.

**Rule of thumb:** core deps (`numpy`, `aiohttp`, `soundfile`, `sounddevice`) are
normal top-level imports. Optional extras (`torch`, `transformers`, `qwen_tts`,
`anthropic`, `openrouter`) are imported with plain `import` inside the constructor
that needs them.

## Commands

```bash
uv sync --extra local --extra dev   # voice + tooling (heavy: torch)
uv sync                             # text-only: 16 packages, no torch
uv run make test          # stdlib unittest discovery, no deps needed
make config               # regenerate config.toml + .env.example from SETTINGS
make print-config         # effective config, secrets masked
make text PROMPT="hi"     # one brain turn, no mic/TTS
make once                 # one voice turn, verbose
make run                  # loop
make lint typecheck       # ruff / pyright (dev extra)
KALTSIT_SLOW=1 KALTSIT_TEST_AUDIO=/path.wav pytest -m slow
```

## Verification status (read this before claiming something works)

Verified in the authoring environment:
- `python3 -m compileall -q src scripts tests` — clean
- `python3 -m unittest discover -s tests -t .` — 148 passed, 1 skipped
- same suite on CPython **3.12.15** inside the uv-managed `.venv` — 148 passed
- `python3 -m kaltsit --help/--version/--text` — clean behaviour, clean errors
- `pyproject.toml` parses; entry point correct; `uv lock` resolves 136 packages for 3.12

**Not verified** (needs a GPU, model weights, and `pip install -e ".[dev]"`):
Whisper loading/transcription, Qwen3-TTS loading/cloning, aiohttp Gemma request,
anthropic/OpenRouter calls, sounddevice capture/playback, PyInstaller build.
Treat those paths as "written but unrun" until someone executes them.
