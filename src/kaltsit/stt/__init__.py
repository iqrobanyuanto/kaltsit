"""Speech-to-text subsystem: engine registry.

``ENGINES`` maps ``stt.engine`` to an adapter and ``build_stt`` is the only place
the choice is made, so no caller branches on engine names.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from kaltsit.config import STT_ENGINES, Config, SttConfig
from kaltsit.errors import ConfigError
from kaltsit.stt.whisper import WhisperSTT

ENGINES: dict[str, Callable[[SttConfig], Any]] = {
    "whisper": WhisperSTT,
}

assert tuple(ENGINES) == STT_ENGINES, "engine registry and config disagree"


def build_stt(config: Config, engine: str | None = None) -> Any:
    """Instantiate the configured STT engine, failing loudly on unknown names."""
    name = (engine or config.stt.engine or "whisper").strip().lower()
    if name not in ENGINES:
        raise ConfigError(f"unknown stt engine {name!r}; choose from {sorted(ENGINES)}")
    return ENGINES[name](config.stt)
