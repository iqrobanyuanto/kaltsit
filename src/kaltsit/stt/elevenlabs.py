"""ElevenLabs STT adapter: config -> client, audio array -> transcript."""

from __future__ import annotations

from typing import Any

from kaltsit.api.elevenlabs.stt import ElevenLabsSttClient
from kaltsit.config import SttConfig


class ElevenLabsStt:
    def __init__(self, config: SttConfig) -> None:
        self.config = config
        self._client = ElevenLabsSttClient(config.require_api_key(), model=config.model)

    def transcribe(self, audio: Any, sampling_rate: int = 16000) -> str:
        return self._client.transcribe(audio, sampling_rate)
