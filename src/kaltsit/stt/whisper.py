"""STT adapter: config in, transcript out. Transport lives in ``kaltsit.api.whisper``."""

from __future__ import annotations

from typing import Any

from kaltsit.api.whisper import WhisperClient
from kaltsit.config import SttConfig


class WhisperSTT:
    def __init__(self, config: SttConfig) -> None:
        self._client = WhisperClient(config.model_id, device=config.device)

    def transcribe(self, audio: Any, sampling_rate: int = 16000) -> str:
        """Transcribe a float32 array or an audio file path."""
        return self._client.transcribe(audio, sampling_rate)
