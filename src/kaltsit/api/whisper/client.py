"""A single Whisper transcription call, with no knowledge of the pipeline."""

from __future__ import annotations

import logging
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np

from kaltsit.device import detect_device, is_cuda
from kaltsit.errors import TranscriptionError

log = logging.getLogger(__name__)


class WhisperClient:
    """Owns the model, the device/dtype decision, and inference.

    ``pipeline``/``torch_module`` are injectable so tests can exercise payload
    construction and error handling without torch installed.
    """

    def __init__(
        self,
        model_id: str,
        *,
        device: str = "",
        pipeline: Any | None = None,
        torch_module: Any | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = detect_device(device)

        if pipeline is not None:
            self._pipeline = pipeline
            self._torch = torch_module
            return

        # Optional (local extra); type checker can't see it when uninstalled.
        import torch  # pyright: ignore[reportMissingImports]
        from transformers import (  # pyright: ignore[reportMissingImports]
            AutoModelForSpeechSeq2Seq,
            AutoProcessor,
        )
        from transformers import (  # pyright: ignore[reportMissingImports]
            pipeline as build_pipeline,
        )

        dtype = torch.float16 if is_cuda(self.device) else torch.float32
        log.info("Loading STT model %s on %s", model_id, self.device)
        try:
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                model_id,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                use_safetensors=True,
            ).to(self.device)
            processor = AutoProcessor.from_pretrained(model_id)
            self._pipeline = build_pipeline(
                "automatic-speech-recognition",
                model=model,
                tokenizer=processor.tokenizer,
                feature_extractor=processor.feature_extractor,
                torch_dtype=dtype,
                device=self.device,
            )
        except Exception as exc:
            raise TranscriptionError(f"could not load {model_id}: {exc}") from exc
        self._torch = torch

    def _inference_context(self):
        return self._torch.inference_mode() if self._torch is not None else nullcontext()

    def _build_payload(self, audio: Any, sampling_rate: int) -> Any | None:
        """Return a pipeline payload, or None when there is nothing to transcribe."""
        if isinstance(audio, (str, Path)):
            target = Path(audio)
            if not target.is_file():
                raise TranscriptionError(f"audio file not found: {target}")
            return str(target)

        array = audio
        if not hasattr(array, "dtype"):
            array = np.asarray(array, dtype=np.float32)

        if getattr(array, "size", 0) == 0:
            return None
        return {"raw": array, "sampling_rate": sampling_rate}

    def transcribe(self, audio: Any, sampling_rate: int = 16000) -> str:
        """Transcribe a 1-D float32 array (or a path to an audio file)."""
        payload = self._build_payload(audio, sampling_rate)
        if payload is None:
            return ""

        try:
            with self._inference_context():
                result = self._pipeline(payload)
        except TranscriptionError:
            raise
        except Exception as exc:
            raise TranscriptionError(f"transcription failed: {exc}") from exc

        if isinstance(result, str):
            return result.strip()
        return (result.get("text") or "").strip()
