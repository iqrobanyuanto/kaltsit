"""Whisper transport: payload construction and error handling (no torch needed)."""

from __future__ import annotations

import contextlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from kaltsit.api.whisper import WhisperClient
from kaltsit.errors import TranscriptionError


class FakePipeline:
    def __init__(self, result=None, error=None):
        self.result = result if result is not None else {"text": "hello"}
        self.error = error
        self.payloads = []

    def __call__(self, payload):
        self.payloads.append(payload)
        if self.error:
            raise self.error
        return self.result


def make_client(pipeline=None):
    fake = pipeline or FakePipeline()
    return WhisperClient("test/model", pipeline=fake), fake


class TestWhisperClient(unittest.TestCase):
    def test_array_payload_shape(self):
        client, pipeline = make_client()
        audio = SimpleNamespace(size=4, dtype="float32")

        text = client.transcribe(audio, 8000)

        self.assertEqual(text, "hello")
        self.assertEqual(pipeline.payloads[0]["raw"], audio)
        self.assertEqual(pipeline.payloads[0]["sampling_rate"], 8000)

    def test_output_is_stripped(self):
        client, _ = make_client(FakePipeline(result={"text": "  hi there  "}))
        self.assertEqual(client.transcribe(SimpleNamespace(size=4, dtype="float32")), "hi there")

    def test_plain_string_result_supported(self):
        client, _ = make_client(FakePipeline(result="  plain  "))
        self.assertEqual(client.transcribe(SimpleNamespace(size=4, dtype="float32")), "plain")

    def test_empty_array_returns_empty_without_inference(self):
        client, pipeline = make_client()
        self.assertEqual(client.transcribe(SimpleNamespace(size=0, dtype="float32")), "")
        self.assertEqual(pipeline.payloads, [])

    def test_file_path_is_passed_through(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.wav"
            path.write_bytes(b"RIFF")
            client, pipeline = make_client()
            client.transcribe(path)
        self.assertEqual(pipeline.payloads[0], str(path))

    def test_missing_file_raises(self):
        client, pipeline = make_client()
        with self.assertRaises(TranscriptionError) as ctx:
            client.transcribe("/nonexistent/clip.wav")
        self.assertIn("not found", str(ctx.exception))
        self.assertEqual(pipeline.payloads, [])

    def test_inference_error_is_wrapped(self):
        client, _ = make_client(FakePipeline(error=RuntimeError("cuda oom")))
        with self.assertRaises(TranscriptionError) as ctx:
            client.transcribe(SimpleNamespace(size=4, dtype="float32"))
        self.assertIn("cuda oom", str(ctx.exception))

    def test_works_without_torch_module(self):
        # No torch injected -> nullcontext instead of inference_mode.
        client, _ = make_client()
        with contextlib.suppress(TranscriptionError):
            client.transcribe(SimpleNamespace(size=4, dtype="float32"))


if __name__ == "__main__":
    unittest.main()
