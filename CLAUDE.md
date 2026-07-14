# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Run the app
make run
# or directly:
PYTHONPATH=src python3 src/cmd/main.py

# Install dependencies
pip install -e .

# Run tests
pytest

# Run a single test
pytest tests/test_speech_to_text.py
```

## Architecture

Kaltsit is a voice AI agent with a Arknights character persona. The full pipeline is: microphone → STT → LLM inference → TTS → speaker. Currently `src/cmd/main.py` only runs the audio record/playback loop; the STT, LLM, and TTS steps are commented out and under active development.

**Pipeline services** (`src/services/`):
- `audio_stream/` — mic recording and playback via `sounddevice`; also provides stream buffering via `soundfile`
- `stt/` — Whisper large-v3-turbo via HuggingFace `transformers` pipeline; loads model on every call (no caching)
- `tts/` — Qwen3-TTS with voice cloning; reference audio is hardcoded to `/home/xeloreon/projects/kaltsit/audio-datasets/` (Japanese lines from the Arknights character)
- `main_kaltsit/` — `GemmaInference` wraps the API client; maintains a global `chat_history` string as a simple in-context memory

**API client** (`src/api_calls/gemma4b/`):
- Hits a remote ngrok endpoint (`https://panda-fit-forcibly.ngrok-free.app/v1/chat/completions`) serving a Gemma 4B model with an OpenAI-compatible API
- All inference is async (`aiohttp`); `generate_response_sync` wraps it with `asyncio.run()`

**`PYTHONPATH=src`** must be set when running — imports use bare `services.*` and `api_calls.*` paths (not `src.services.*`). Tests use absolute imports from project root instead.
