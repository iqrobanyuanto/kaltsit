"""Text-to-speech subsystem: engine registry.

``ENGINES`` maps ``tts.engine`` to an adapter and ``build_tts`` is the only place
the choice is made, so no caller branches on engine names.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from kaltsit.config import TTS_ENGINES, Config, TtsConfig
from kaltsit.errors import ConfigError
from kaltsit.tts.qwen import QwenTTS

ENGINES: dict[str, Callable[[TtsConfig], Any]] = {
    "qwen": QwenTTS,
}

assert tuple(ENGINES) == TTS_ENGINES, "engine registry and config disagree"


def build_tts(config: Config, engine: str | None = None) -> Any:
    """Instantiate the configured TTS engine, failing loudly on unknown names."""
    name = (engine or config.tts.engine or "qwen").strip().lower()
    if name not in ENGINES:
        raise ConfigError(f"unknown tts engine {name!r}; choose from {sorted(ENGINES)}")
    return ENGINES[name](config.tts)
