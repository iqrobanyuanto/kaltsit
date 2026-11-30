"""Speech-to-text subsystem: the engine registry.

No engine ships with kaltsit. Write an adapter — anything with
``transcribe(audio, sampling_rate=16000) -> str`` — add it to ``ENGINES``, and add
the same name to ``STT_ENGINES`` in ``kaltsit.config``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from kaltsit.config import STT_ENGINES, Config, SttConfig
from kaltsit.errors import ConfigError

ENGINES: dict[str, Callable[[SttConfig], Any]] = {}

assert tuple(ENGINES) == STT_ENGINES, "engine registry and config disagree"


def build_stt(config: Config, engine: str | None = None) -> Any:
    """Instantiate the configured STT engine, failing loudly when none exists."""
    if not ENGINES:
        raise ConfigError(
            "no stt engine registered: add an adapter to kaltsit.stt.ENGINES "
            "and its name to STT_ENGINES in config.py"
        )
    name = (engine or config.stt.engine).strip().lower()
    if name not in ENGINES:
        raise ConfigError(f"unknown stt engine {name!r}; choose from {sorted(ENGINES)}")
    return ENGINES[name](config.stt)
