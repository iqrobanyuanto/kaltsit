"""Voice manifest loading and validation. Pure stdlib."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from kaltsit.errors import ConfigError
from kaltsit.tts.voice import load_voice_prompt


class VoiceManifestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.audio = self.dir / "ref.wav"
        self.audio.write_bytes(b"RIFF")

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, data):
        path = self.dir / "manifest.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path


class TestVoiceManifest(VoiceManifestCase):
    def test_loads_relative_audio(self):
        manifest = self.write(
            {"references": [{"audio": "ref.wav", "text": "hello"}]}
        )
        voice = load_voice_prompt(manifest)
        self.assertEqual(len(voice.references), 1)
        self.assertEqual(voice.references[0].audio, self.audio)
        self.assertEqual(voice.references[0].text, "hello")
        self.assertTrue(voice.x_vector_only_mode)

    def test_absolute_audio_kept(self):
        manifest = self.write(
            {"references": [{"audio": str(self.audio), "text": "hello"}]}
        )
        voice = load_voice_prompt(manifest)
        self.assertEqual(voice.references[0].audio, self.audio)

    def test_x_vector_mode_can_be_disabled(self):
        manifest = self.write(
            {
                "x_vector_only_mode": False,
                "references": [{"audio": "ref.wav", "text": "hello"}],
            }
        )
        self.assertFalse(load_voice_prompt(manifest).x_vector_only_mode)

    def test_multiple_references(self):
        second = self.dir / "ref2.wav"
        second.write_bytes(b"RIFF")
        manifest = self.write(
            {
                "references": [
                    {"audio": "ref.wav", "text": "one"},
                    {"audio": "ref2.wav", "text": "two"},
                ]
            }
        )
        voice = load_voice_prompt(manifest)
        self.assertEqual([r.text for r in voice.references], ["one", "two"])

    def test_missing_manifest(self):
        with self.assertRaises(ConfigError) as ctx:
            load_voice_prompt(self.dir / "nope.json")
        self.assertIn("not found", str(ctx.exception))

    def test_invalid_json(self):
        path = self.dir / "manifest.json"
        path.write_text("{not json", encoding="utf-8")
        with self.assertRaises(ConfigError) as ctx:
            load_voice_prompt(path)
        self.assertIn("not valid JSON", str(ctx.exception))

    def test_no_references(self):
        manifest = self.write({"references": []})
        with self.assertRaises(ConfigError) as ctx:
            load_voice_prompt(manifest)
        self.assertIn("no references", str(ctx.exception))

    def test_reference_requires_audio_and_text(self):
        manifest = self.write({"references": [{"audio": "ref.wav"}]})
        with self.assertRaises(ConfigError) as ctx:
            load_voice_prompt(manifest)
        self.assertIn("needs 'audio' and 'text'", str(ctx.exception))

    def test_missing_audio_file_is_named(self):
        manifest = self.write(
            {"references": [{"audio": "ref.wav", "text": "ok"}, {"audio": "gone.wav", "text": "x"}]}
        )
        with self.assertRaises(ConfigError) as ctx:
            load_voice_prompt(manifest)
        self.assertIn("gone.wav", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
