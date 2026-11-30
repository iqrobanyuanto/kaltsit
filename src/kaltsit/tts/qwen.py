"""TTS adapter: voice manifest + sentence streaming over ``kaltsit.api.qwen_tts``."""

from __future__ import annotations

import logging
from collections.abc import Generator
from typing import Any

from kaltsit.api.qwen_tts import QwenTTSClient
from kaltsit.config import TtsConfig
from kaltsit.tts.stream import split_sentences, stream_audio
from kaltsit.tts.voice import load_voice_prompt

log = logging.getLogger(__name__)


class QwenTTS:
    def __init__(self, config: TtsConfig) -> None:
        self.config = config
        # Validate the manifest first: fail before loading a multi-GB model.
        self._voice = load_voice_prompt(config.voice_manifest)
        self._client = QwenTTSClient(
            config.model_id,
            device=config.device,
            dtype=config.dtype,
        )
        self._prompt = self._client.create_prompt(
            [str(reference.audio) for reference in self._voice.references],
            [reference.text for reference in self._voice.references],
            x_vector_only_mode=self._voice.x_vector_only_mode,
        )

    def synthesize(self, text: str) -> tuple[Any, int]:
        """Generate audio for one sentence."""
        return self._client.generate(
            text,
            language=self.config.language,
            prompt=self._prompt,
        )

    def stream(self, text: str) -> Generator[tuple[Any, int], None, None]:
        """Yield ``(audio, sample_rate)`` per sentence, overlapping synth and playback."""
        sentences = split_sentences(text)
        if not sentences:
            log.warning("Nothing to synthesize")
            return
        log.info("Synthesizing %d sentence(s)", len(sentences))
        yield from stream_audio(sentences, self.synthesize, pipelined=self.config.pipelined)
