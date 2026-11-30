"""Qwen3-TTS model calls, with no knowledge of manifests, sentences, or streaming."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np

from kaltsit.device import detect_device, is_cuda
from kaltsit.errors import ConfigError, SynthesisError

log = logging.getLogger(__name__)

_TORCH_DTYPES = ("float32", "float16", "bfloat16")


def to_audio(value: Any) -> np.ndarray:
    """Normalize model output into a 1-D float32 numpy array.

    Qwen3-TTS has shipped numpy arrays, torch tensors, and lists of either.
    """
    if isinstance(value, (list, tuple)):
        parts = [to_audio(item) for item in value]
        if not parts:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(parts)
    if hasattr(value, "detach"):  # torch.Tensor
        value = value.detach().cpu().float().numpy()
    return np.asarray(value, dtype=np.float32).reshape(-1)


class QwenTTSClient:
    """Owns the TTS model and the device/dtype decision.

    ``model``/``torch_module``/``normalize`` are injectable for tests, so this
    module is importable and testable without torch or qwen-tts installed.
    """

    def __init__(
        self,
        model_id: str,
        *,
        device: str = "",
        dtype: str = "bfloat16",
        model: Any | None = None,
        torch_module: Any | None = None,
        normalize: Any | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = detect_device(device)
        self._normalize = normalize or to_audio

        if model is not None:
            self._model = model
            self._torch = torch_module
            return

        # Optional (local extra); type checker can't see it when uninstalled.
        import torch  # pyright: ignore[reportMissingImports]
        from qwen_tts import Qwen3TTSModel  # pyright: ignore[reportMissingImports]

        dtype_name = dtype if is_cuda(self.device) else "float32"
        if dtype_name not in _TORCH_DTYPES:
            raise ConfigError(f"TTS_DTYPE must be one of {list(_TORCH_DTYPES)}, got {dtype_name!r}")

        log.info("Loading TTS model %s on %s (%s)", model_id, self.device, dtype_name)
        try:
            self._model = Qwen3TTSModel.from_pretrained(
                model_id,
                device_map=self.device,
                dtype=getattr(torch, dtype_name),
            )
        except Exception as exc:
            raise SynthesisError(f"could not load {model_id}: {exc}") from exc
        self._torch = torch

    def create_prompt(
        self,
        audio_paths: Sequence[str],
        texts: Sequence[str],
        *,
        x_vector_only_mode: bool = True,
    ) -> Any:
        """Build a voice-clone prompt from reference clips."""
        if not audio_paths:
            raise ConfigError("voice cloning needs at least one reference audio file")
        if len(audio_paths) != len(texts):
            raise ConfigError("each reference audio needs exactly one transcript")
        try:
            return self._model.create_voice_clone_prompt(
                ref_audio=list(audio_paths),
                ref_text=list(texts),
                x_vector_only_mode=x_vector_only_mode,
            )
        except Exception as exc:
            raise SynthesisError(f"could not build voice clone prompt: {exc}") from exc

    def generate(self, text: str, *, language: str, prompt: Any) -> tuple[Any, int]:
        """Synthesize one chunk of text and return ``(audio, sample_rate)``."""
        if not text.strip():
            raise SynthesisError("refusing to synthesize empty text")
        try:
            wavs, sample_rate = self._model.generate_voice_clone(
                text=[text],
                language=[language],
                voice_clone_prompt=prompt,
            )
        except Exception as exc:
            raise SynthesisError(f"synthesis failed: {exc}") from exc

        if not wavs:
            raise SynthesisError("model returned no audio")
        return self._normalize(wavs[0]), int(sample_rate)
