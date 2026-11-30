"""Integration tests that need model weights. Opt in with KALTSIT_SLOW=1."""

from __future__ import annotations

import os
import unittest
from pathlib import Path

SLOW = os.getenv("KALTSIT_SLOW") == "1"
AUDIO = Path(os.getenv("KALTSIT_TEST_AUDIO", "kaltsit-trust-tap-lines.wav"))


@unittest.skipUnless(SLOW, "set KALTSIT_SLOW=1 to run model-backed tests")
@unittest.skipUnless(AUDIO.is_file(), f"test audio not found: {AUDIO}")
class TestWhisperIntegration(unittest.TestCase):
    def test_transcribes_audio_file(self):
        from kaltsit.config import default_config
        from kaltsit.stt.whisper import WhisperSTT

        stt = WhisperSTT(default_config().stt)
        text = stt.transcribe(AUDIO)
        self.assertTrue(text.strip())


if __name__ == "__main__":
    unittest.main()
