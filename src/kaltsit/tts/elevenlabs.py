"""ElevenLabs TTS adapter: config -> client, sentences -> streamed audio."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any

from kaltsit.api.elevenlabs import ElevenLabsClient
from kaltsit.config import TtsConfig
from kaltsit.errors import ConfigError
from kaltsit.tts.stream import split_sentences, stream_audio


class ElevenLabsTTS:
    def __init__(self, config: TtsConfig) -> None:
        if not config.elevenlabs_api_key:
            raise ConfigError("ELEVENLABS_API_KEY is required when TTS_ENGINE=elevenlabs")
        if not config.elevenlabs_voice_id:
            raise ConfigError("ELEVENLABS_VOICE_ID is required when TTS_ENGINE=elevenlabs")
        self.config = config
        self._client = ElevenLabsClient(config.elevenlabs_api_key)

    def synthesize(self, text: str) -> tuple[Any, int]:
        """Generate audio for one sentence."""
        return self._client.synthesize(
            text,
            voice_id=self.config.elevenlabs_voice_id,
            model_id=self.config.elevenlabs_model,
        )

    def stream(self, text: str) -> Generator[tuple[Any, int], None, None]:
        """Yield ``(audio, sample_rate)`` per sentence, overlapping synth and playback."""
        sentences = split_sentences(text)
        if not sentences:
            return
        yield from stream_audio(sentences, self.synthesize, pipelined=self.config.pipelined)
