"""Qwen3-TTS transport: prompt creation and generation, with a fake model."""

from __future__ import annotations

import unittest

from kaltsit.api.qwen_tts import QwenTTSClient
from kaltsit.errors import ConfigError, SynthesisError


class FakeModel:
    def __init__(self, wavs=None, sample_rate=24000, error=None):
        self.wavs = wavs if wavs is not None else ["wav"]
        self.sample_rate = sample_rate
        self.error = error
        self.prompt_kwargs = None
        self.generate_kwargs = None

    def create_voice_clone_prompt(self, **kwargs):
        if self.error:
            raise self.error
        self.prompt_kwargs = kwargs
        return "prompt-object"

    def generate_voice_clone(self, **kwargs):
        if self.error:
            raise self.error
        self.generate_kwargs = kwargs
        return self.wavs, self.sample_rate


def make_client(**kwargs):
    model = FakeModel(**kwargs)
    client = QwenTTSClient("test/tts", model=model, normalize=lambda value: value)
    return client, model


class TestCreatePrompt(unittest.TestCase):
    def test_forwards_references(self):
        client, model = make_client()
        prompt = client.create_prompt(
            ["/a.wav", "/b.wav"], ["one", "two"], x_vector_only_mode=False
        )
        self.assertEqual(prompt, "prompt-object")
        self.assertEqual(model.prompt_kwargs["ref_audio"], ["/a.wav", "/b.wav"])
        self.assertEqual(model.prompt_kwargs["ref_text"], ["one", "two"])
        self.assertFalse(model.prompt_kwargs["x_vector_only_mode"])

    def test_defaults_to_x_vector_mode(self):
        client, model = make_client()
        client.create_prompt(["/a.wav"], ["one"])
        self.assertTrue(model.prompt_kwargs["x_vector_only_mode"])

    def test_empty_references_rejected(self):
        client, _ = make_client()
        with self.assertRaises(ConfigError):
            client.create_prompt([], [])

    def test_mismatched_lengths_rejected(self):
        client, _ = make_client()
        with self.assertRaises(ConfigError):
            client.create_prompt(["/a.wav", "/b.wav"], ["one"])

    def test_model_error_wrapped(self):
        client, _ = make_client(error=RuntimeError("bad audio"))
        with self.assertRaises(SynthesisError) as ctx:
            client.create_prompt(["/a.wav"], ["one"])
        self.assertIn("bad audio", str(ctx.exception))


class TestGenerate(unittest.TestCase):
    def test_forwards_text_language_and_prompt(self):
        client, model = make_client()
        audio, sample_rate = client.generate("hello.", language="Japanese", prompt="p")
        self.assertEqual(audio, "wav")
        self.assertEqual(sample_rate, 24000)
        self.assertEqual(model.generate_kwargs["text"], ["hello."])
        self.assertEqual(model.generate_kwargs["language"], ["Japanese"])
        self.assertEqual(model.generate_kwargs["voice_clone_prompt"], "p")

    def test_empty_text_rejected(self):
        client, model = make_client()
        with self.assertRaises(SynthesisError):
            client.generate("   ", language="Auto", prompt="p")
        self.assertIsNone(model.generate_kwargs)

    def test_no_audio_returned(self):
        client, _ = make_client(wavs=[])
        with self.assertRaises(SynthesisError):
            client.generate("hi", language="Auto", prompt="p")

    def test_model_error_wrapped(self):
        client, _ = make_client(error=RuntimeError("glitch"))
        with self.assertRaises(SynthesisError) as ctx:
            client.generate("hi", language="Auto", prompt="p")
        self.assertIn("glitch", str(ctx.exception))

    def test_sample_rate_is_int(self):
        client, _ = make_client(sample_rate="24000")
        _, sample_rate = client.generate("hi", language="Auto", prompt="p")
        self.assertEqual(sample_rate, 24000)


if __name__ == "__main__":
    unittest.main()
