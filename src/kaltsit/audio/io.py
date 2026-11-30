"""WAV file / buffer helpers (``soundfile`` only)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import soundfile as sf


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    data, sample_rate = sf.read(str(path), dtype="float32")
    return np.asarray(data), int(sample_rate)


def write_wav(path: str | Path, audio: np.ndarray, sample_rate: int) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(target), np.asarray(audio), samplerate=sample_rate)
    return target


def to_wav_bytes(audio: np.ndarray, sample_rate: int) -> io.BytesIO:
    buffer = io.BytesIO()
    sf.write(buffer, np.asarray(audio), samplerate=sample_rate, format="WAV")
    buffer.seek(0)
    return buffer
