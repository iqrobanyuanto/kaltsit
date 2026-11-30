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

Voice assistant: **mic → VAD → stt engine → LLM → tts engine → speaker**.
Only the brain ships implementations; the speech engines are empty registries you
fill in. Package is `kaltsit` under `src/`. Entry point `kaltsit.cli:main`.

```
src/kaltsit/
├── cli.py            argparse + wiring + logging
├── pipeline.py       turn loop; all deps injected
├── config.py         the ONLY os.environ reader
├── errors.py         KaltsitError hierarchy
├── audio/            vad.py (pure), capture.py, playback.py
├── stt/__init__.py   ENGINE registry (empty) + build_stt
├── tts/__init__.py   ENGINE registry (elevenlabs) + build_tts
├── tts/elevenlabs.py ElevenLabsTTS: sentences -> SDK -> float32 PCM
├── tts/stream.py     pure splitting + cancellable pipeline
└── brain/            base/persona/memory/agent + providers.py (all three adapters)
```

## The one rule that keeps this clean

**The pure core must stay importable with the standard library alone:**
`config.py`, `errors.py`, `pipeline.py`, `audio/vad.py`, `tts/stream.py`,
`tts/voice.py`, `brain/base.py`, `brain/persona.py`, `brain/memory.py`,
`brain/agent.py`, `brain/providers.py`.

The adapters (`brain/providers.py` plus any engine you register) and the
transports (`api/*`) need only the core dependencies at import time: optional
packages (anthropic, openrouter, whatever an engine needs) are imported lazily
inside the constructor that uses them.

Consequence: `make test` (153 unit tests) runs with the core install only — no
torch, no models, no network, no API keys. If you add a heavy or provider import
at module scope in one of those files, you break that and the seam rots.

**Rule of thumb:** core deps (`numpy`, `soundfile`, `sounddevice`) are normal
top-level imports. Optional packages (`anthropic`, `openrouter`, engine extras)
are imported with plain `import` inside the constructor that needs them.

## Commands

```bash
uv sync --extra elevenlabs --extra dev   # TTS engine + tooling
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
- `python3 -m unittest discover -s tests -t .` — 141 passed, 1 skipped
- same suite on CPython **3.12** inside the uv-managed `.venv` — 141 passed
- `python3 -m kaltsit --help/--version/--text` — clean behaviour, clean errors
- `pyproject.toml` parses; entry point correct; `uv lock` resolves 38 packages for 3.12

**Not verified** (needs a key/hardware, and `pip install -e ".[dev]"`): live
Gemma request, anthropic/OpenRouter calls, a live ElevenLabs call (the SDK object
construction and call shape are tested with a fake), sounddevice capture/playback
(PortAudio missing on this host), PyInstaller build. Treat those paths as
"written but unrun" until someone executes them.
