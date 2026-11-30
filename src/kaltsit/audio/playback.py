"""Speaker output. The only module that touches ``sounddevice`` for output."""

from __future__ import annotations

import numpy as np
import sounddevice as sd

from kaltsit.errors import AudioError


class Speaker:
    def play(self, audio: np.ndarray, sample_rate: int) -> None:
        """Play a buffer and block until it finishes."""
        try:
            sd.play(audio, samplerate=sample_rate)
            sd.wait()
        except sd.PortAudioError as exc:  # type: ignore[attr-defined]
            raise AudioError(f"playback failed: {exc}") from exc
