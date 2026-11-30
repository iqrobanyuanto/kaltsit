# Known issues (0.2.0)

## Verified as fixed

| Was | Now |
|---|---|
| `pyproject.toml` unparseable (missing comma) | valid; `requires-python>=3.12` |
| torch/transformers/anthropic/openrouter were mandatory for every install | core is 16 packages (no ML stack); extras `local`/`claude`/`openrouter`/`dev`; optional deps imported lazily, missing SDK → `ModuleNotFoundError` |
| entry point `src.main:main` missing | `kaltsit.cli:main`, src layout, `python -m kaltsit` works |
| startup required all provider keys | only the selected provider is constructed; missing key → `ConfigError` naming it |
| TTS hardcoded `cuda:0` + absolute audio path | device auto-detects with CPU fallback; references come from `assets/voice/*/manifest.json` |
| Whisper reloaded every turn | `WhisperSTT.__init__` loads once |
| TTS producer thread leaked on abort | cancel event + `thread.join(timeout)` in `finally`; regression test |
| unbounded `chat_history` in system prompt | `ConversationMemory` bounded by turns *and* chars; history sent as real turns |
| `ClaudeClient` could return `None` | no text block → `ProviderError`; `None`/empty reply rejected by the agent |
| `asyncio.run` per turn | no event loop: every transport is sync |
| async fn wrapping sync SDKs | brain interface is sync; only Gemma is async internally |
| empty recording fed to the pipeline | `run_once` guards empty and `min_speech_duration` |
| idle wait counted against the speech cap | separate `idle_timeout` vs `max_speech_duration` |
| `Exception` swallowed with no traceback | `KaltsitError` → warning; anything else → `log.exception`; `--strict` |
| tests unrunnable / no coverage | 61 stdlib unit tests; slow test opt-in |
| hardcoded model IDs / thresholds / paths | all in `config.py` + `.env.example` |
| config defaults duplicated across dataclasses and `from_env`; no single reference | one `SETTINGS` table; `config.toml` + `.env.example` generated from it; `--print-config`; secrets env-only; drift-guarded by tests |
| `os.getenv` scattered | only `config.py` |
| Qwen output assumed numpy | `_to_audio` handles ndarray/list/torch.Tensor |
| `ChatCompletion` naming, docstring after print, stale `InputStream` docstring, dead `record_stream`, wrong return annotation | removed/renamed/rewritten with the modules |
| STT/TTS mixed model loading, device logic, output normalization, manifest parsing, and streaming | split: `api/whisper` + `api/qwen_tts` (transport), `tts/voice.py` + `tts/stream.py` (pure), thin `stt/`/`tts/` adapters |
| empty `open_ai/llm.py` stub, unused deps | deleted |
| stale README / CLAUDE.md | rewritten to match reality |
| WAVs and `kaltsit.spec` at repo root | `data/` + `assets/`; spec now generated into `build/` (tracked copy deleted) |

## Still open

### 🟠 Unverified runtime paths
Everything model/hardware-backed is written but has not been executed in the
authoring environment (no deps installed): Whisper load/transcribe, Qwen3-TTS
load/clone/synthesize, Gemma/Claude/OpenRouter live calls, sounddevice
capture/playback, PyInstaller build.

**Check** `pip install -e ".[dev]"`, then `make text PROMPT=hi`,
`make once`, `KALTSIT_SLOW=1 pytest -m slow`.

### 🟠 Default Gemma endpoint is a temporary ngrok tunnel
Unauthenticated unless `GEMMA_API_KEY` is set, and the host will rotate.
**Fix** point `GEMMA_BASE_URL` at a stable deployment; set a key if the server
supports one.

### 🟡 Interpreter is pinned to 3.12
`.python-version` = 3.12, `requires-python = ">=3.12"`. Your system Python may be
newer (3.15 as of writing); 3.15 currently cannot install because onnxruntime
(via `qwen-tts`) has no cp315 wheels. Use `uv run ...` rather than the system
`python3`, or activate `.venv`. Bump both files together when onnxruntime ships
cp315 wheels.
**Fix** pin a venv on 3.12; nothing in the repo enforces the version.

### 🟡 No barge-in
Playback blocks; the user cannot interrupt mid-sentence.
**Fix** play in a thread and poll the mic for speech, or use an output stream with
a stop flag.

### 🟡 No LLM token streaming into TTS
The full reply is generated before the first sentence is synthesized, so
time-to-first-audio = LLM latency + TTS latency.
**Fix** stream provider deltas, buffer to the first sentence boundary, feed
`stream_audio` incrementally.

### 🟡 No persistence
`ConversationMemory` dies with the process.
**Fix** append turns to `data/history.jsonl` and restore on start (respecting the
same caps).

### 🟡 PyInstaller build untested
`make build` targets `src/kaltsit/__main__.py` with `--paths src`, spec goes to
`build/`. Model weights are not bundled; expect a large binary and runtime
downloads. Transformers/qwen_tts may need `--collect-all` / hidden imports.

### 🟡 No CI
`make lint`/`make typecheck`/`make test` exist but nothing runs them on push.
**Fix** a single GitHub Actions job on Python 3.12 with the `dev` extra.

### 🟡 Remaining minor items
- `openrouter` SDK has no timeout wired (`brain/providers.py`); Anthropic and
  Gemma do.
- `tests/unit/test_providers.py` asserts the missing-credential path; there is no
  test for a *successful* claude/openrouter construction (would need the SDK mocked).
- `assets/voice/kaltsit/manifest.json` contains the author's absolute path. Valid
  but not portable; replace with a relative path inside `data/` when sharing.
- `Recording.wav`, `output.wav`, `Recording.wav:Zone.Identifier` are still
  tracked in git despite `*.wav` being ignored (predate the rule). Remove with
  `git rm --cached` when the user approves.
- Gemma payload sends no `max_tokens`/`temperature`; `GEMMA_MODEL` empty by
  default to preserve the legacy endpoint's behaviour.
