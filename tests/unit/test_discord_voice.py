"""Discord voice output: PCM conversion and the join/no-join behaviour."""

from __future__ import annotations

import unittest

import numpy as np

from kaltsit.discord_voice import DISCORD_CHANNELS, DISCORD_RATE, DiscordVoice, pcm_for_discord


class FakeTTS:
    def __init__(self, chunks=None):
        self.chunks = chunks or [(np.zeros(2400, dtype=np.float32), 24000)]
        self.calls: list[str] = []

    def stream(self, text):
        self.calls.append(text)
        return iter(self.chunks)


class TestPcm(unittest.TestCase):
    def test_out_is_48k_stereo_int16(self):
        mono = np.zeros(2400, dtype=np.float32)  # 0.1s at 24 kHz
        pcm = pcm_for_discord(mono, 24000)

        samples = len(pcm) // 2  # int16
        self.assertEqual(samples, DISCORD_RATE // 10 * DISCORD_CHANNELS)

    def test_duration_is_preserved_when_resampling(self):
        one_second = np.zeros(44100, dtype=np.float32)
        pcm = pcm_for_discord(one_second, 44100)
        self.assertAlmostEqual(len(pcm) / 2 / DISCORD_CHANNELS / DISCORD_RATE, 1.0, places=2)

    def test_values_are_clipped_not_wrapped(self):
        pcm = pcm_for_discord(np.array([2.0, -2.0], dtype=np.float32), DISCORD_RATE)
        samples = np.frombuffer(pcm, dtype="<i2")
        self.assertEqual(set(samples.tolist()), {32767, -32767})


class TestVoice(unittest.TestCase):
    def test_disabled_without_a_channel(self):
        self.assertFalse(DiscordVoice(FakeTTS(), 0).enabled)
        self.assertTrue(DiscordVoice(FakeTTS(), 123).enabled)

    def test_speaking_before_joining_does_nothing(self):
        tts = FakeTTS()
        voice = DiscordVoice(tts, 123)

        import asyncio

        asyncio.run(voice.speak("hello"))
        self.assertEqual(tts.calls, [])

    def test_render_uses_the_tts_stream(self):
        tts = FakeTTS()
        voice = DiscordVoice(tts, 123)
        pcm = voice._render("hi there")
        self.assertEqual(tts.calls, ["hi there"])
        self.assertEqual(len(pcm), 1)


if __name__ == "__main__":
    unittest.main()
