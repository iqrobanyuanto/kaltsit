# Glossary

## Product

**Kaltsit** — the persona (Arknights): cold, aloof, high-status, concise. Encoded
in `brain/persona.py::PERSONA`. Product behaviour = that string plus the memory
instruction; no other personality logic.

**Voice cloning** — reproducing a speaker's voice from reference audio. Qwen3-TTS
`create_voice_clone_prompt` runs once at `QwenTTS.__init__` from the manifest.

**Reference audio / text** — the clip and its transcript used for cloning. Now
data in `assets/voice/<name>/manifest.json`.

**x-vector-only mode** — clone from the speaker embedding only (cheaper, slightly
less faithful). `manifest.json::x_vector_only_mode`.

**Prompt items** (`_prompt_items`) — opaque clone-prompt object returned by
Qwen3-TTS and passed back into `generate_voice_clone`. Not a text prompt.

**Persona prompt** — `brain/persona.py::PERSONA`.

**Memory instruction** — `brain/persona.py::MEMORY_INSTRUCTION`, tells the model
the preceding messages are its prior conversation.

## Audio

**VAD** — voice activity detection. Here: RMS thresholding in
`audio/vad.py::SpeechSegmenter`, not a neural VAD.

**RMS** — `sqrt(mean(x^2))`. Speech signal; threshold `SILENCE_THRESHOLD`
(default 0.009).

**Chunk** — 0.1 s slice of mic input (1600 samples @ 16 kHz). Unit of the VAD.

**Silence run** — consecutive silent chunks; recording stops at
`SILENCE_DURATION` (1.8 s).

**Warmup** — first `WARMUP_DURATION` (2 s) of input discarded.

**Idle timeout** — how long to wait for speech to *start* before giving up.

**Max speech duration** — cap on recording *after* speech starts. Distinct from
idle timeout (0.1.x conflated them).

**Pipelined synthesis** — synthesizing sentence N+1 while N plays.
`tts/stream.py::stream_audio`.

**Sentence boundary** — `[.。．！？!?…]` or newline.

## Models / inference

**STT / TTS** — `stt/whisper.py` (adapter) over `api/whisper` (Whisper
large-v3-turbo), and `tts/qwen.py` (adapter) over `api/qwen_tts`
(Qwen3-TTS 12Hz-0.6B-Base).

**WhisperClient / QwenTTSClient** — the transport objects that actually load the
model and run inference; they know device/dtype, the adapters do not.

**VoicePrompt** — `tts/voice.py`: validated manifest data (references +
x_vector_only_mode). Pure data, no model.

**to_audio** — `api/qwen_tts/client.py`: normalizes list/ndarray/torch.Tensor
model output into a 1-D float32 array.

**Brain** — the LLM behind `brain/base.py::Brain`.

**`BRAIN_CLIENT`** — `gemma` | `claude` | `openrouter`.

**Agent** — `brain/agent.py::KaltsitAgent`: brain + memory + validation. The
pipeline's only entry point to the LLM.

**API transport** — `api/<provider>/client.py`: the only place that knows an SDK,
URL, credential, timeout, or wire format. Returns `api.types.Completion`.

**Completion** — `api/types.py`: `(text, model, finish_reason)`. The only object
that crosses from `api/` into `brain/`.

**split_system** — `brain/base.py`: pulls `system` message(s) out of the canonical
message list, because SDKs disagree on whether system is a message or a parameter.

**Memory** — `brain/memory.py::ConversationMemory`: bounded list of turns.

## Infrastructure

**src layout** — package is `src/kaltsit`; setuptools `where = ["src"]`. Fixes
both the import split and the console script.

**Config** — `config.py`; the only module reading `os.environ`.

**SETTINGS** — the declarative table in `config.py`: section, key, env var,
default, kind, aliases, secret. Single source for defaults and for
`config.toml` / `.env.example` / `--print-config`.

**config.toml** — generated, committed, editable overrides; each key annotated
with the env var that beats it. Never contains secrets.

**Hermetic config** — `Config.from_env(env, load_env_file=False,
load_config_file=False)`, used by tests so a developer's `.env`/`config.toml`
cannot change results.

**Manifest** — `assets/voice/*/manifest.json`; voice references as data.

**Pure core** — modules importable with the stdlib alone; enforced by
`make test` on a dependency-free machine.

**TTS producer thread** — daemon thread per `tts.stream()` call, cancelled in the
consumer's `finally`.

**Shared loop** — `async_runner.run()`; one event loop per process.

**Turn** — one iteration of `Pipeline.run_once()`.
