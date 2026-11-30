"""Microphone capture. The only module that touches ``sounddevice`` for input."""

from __future__ import annotations

import logging

import numpy as np
import sounddevice as sd

from kaltsit.audio.vad import SpeechSegmenter, VadConfig
from kaltsit.config import AudioConfig
from kaltsit.errors import AudioError

log = logging.getLogger(__name__)


class Microphone:
    def __init__(self, config: AudioConfig) -> None:
        self.config = config
        self._chunk_size = max(1, int(config.chunk_duration * config.sample_rate))

    def record(self) -> np.ndarray:
        """Block until one utterance is captured; return 16 kHz mono float32.

        Returns an empty array if no speech started within ``idle_timeout``.
        """
        cfg = self.config
        segmenter = SpeechSegmenter(
            VadConfig(
                sample_rate=cfg.sample_rate,
                chunk_duration=cfg.chunk_duration,
                silence_threshold=cfg.silence_threshold,
                silence_duration=cfg.silence_duration,
                idle_timeout=cfg.idle_timeout,
                max_speech_duration=cfg.max_speech_duration,
            )
        )
        warmup_chunks = max(0, int(cfg.warmup_duration / cfg.chunk_duration))

        log.info("Listening...")
        try:
            with sd.InputStream(
                samplerate=cfg.sample_rate,
                channels=cfg.channels,
                dtype="float32",
            ) as stream:
                for _ in range(warmup_chunks):
                    stream.read(self._chunk_size)

                while True:
                    chunk, overflowed = stream.read(self._chunk_size)
                    if overflowed:
                        log.debug("input overflow; samples were dropped")
                    flat = chunk.astype(np.float32).reshape(-1)
                    if segmenter.feed(flat):
                        break
                    if segmenter.speech_detected:
                        log.debug("rms=%.4f", segmenter.last_level)
        except sd.PortAudioError as exc:  # type: ignore[attr-defined]
            raise AudioError(f"microphone unavailable: {exc}") from exc

        if segmenter.speech_detected:
            log.info("Captured %.1fs of speech", segmenter.duration)
        else:
            log.info("No speech detected within %.1fs", cfg.idle_timeout)

        if not segmenter.chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(
            [np.asarray(c, dtype=np.float32).reshape(-1) for c in segmenter.chunks]
        )
