"""Sentence splitting and the cancellable synthesis pipeline."""

from __future__ import annotations

import time
import unittest

from kaltsit.tts.stream import pipeline, split_sentences, stream_audio


class TestSplitSentences(unittest.TestCase):
    def test_english(self):
        self.assertEqual(
            split_sentences("Hello there. How are you?"),
            ["Hello there.", "How are you?"],
        )

    def test_japanese_full_width(self):
        self.assertEqual(
            split_sentences("これは事実だ。君も答える必要はない！"),
            ["これは事実だ。", "君も答える必要はない！"],
        )

    def test_newlines_are_boundaries(self):
        self.assertEqual(split_sentences("line one\nline two"), ["line one", "line two"])

    def test_ellipsis_and_question(self):
        self.assertEqual(split_sentences("Wait… what?"), ["Wait…", "what?"])

    def test_empty_and_whitespace(self):
        self.assertEqual(split_sentences(""), [])
        self.assertEqual(split_sentences("   \n  "), [])

    def test_no_punctuation_single_sentence(self):
        self.assertEqual(split_sentences("no punctuation here"), ["no punctuation here"])


class TestStreamAudio(unittest.TestCase):
    def test_order_is_preserved(self):
        seen = []

        def synth(sentence):
            seen.append(sentence)
            return (f"audio:{sentence}", 24000)

        sentences = ["one.", "two.", "three."]
        out = list(stream_audio(sentences, synth, pipelined=False))
        self.assertEqual(
            out,
            [("audio:one.", 24000), ("audio:two.", 24000), ("audio:three.", 24000)],
        )
        self.assertEqual(seen, sentences)

    def test_pipelined_preserves_order(self):
        def synth(sentence):
            return sentence.upper()

        sentences = [f"s{i}." for i in range(10)]
        self.assertEqual(list(stream_audio(sentences, synth)), [s.upper() for s in sentences])

    def test_empty_yields_nothing(self):
        self.assertEqual(list(stream_audio([], lambda s: s)), [])


class TestPipeline(unittest.TestCase):
    def test_relays_producer_exception(self):
        def broken():
            yield "first"
            raise ValueError("boom")

        gen = pipeline(broken)
        self.assertEqual(next(gen), "first")
        with self.assertRaises(ValueError):
            next(gen)
        gen.close()

    def test_consumer_abort_does_not_hang(self):
        gen = pipeline(lambda: iter(range(500)))
        next(gen)
        next(gen)
        started = time.monotonic()
        gen.close()
        self.assertLess(
            time.monotonic() - started,
            2.0,
            "producer leaked / blocked after consumer abort",
        )

    def test_abort_then_reuse(self):
        gen = pipeline(lambda: iter(range(100)))
        next(gen)
        gen.close()
        self.assertEqual(list(pipeline(lambda: ["a", "b"])), ["a", "b"])

    def test_backpressure_still_delivers_everything(self):
        self.assertEqual(list(pipeline(lambda: iter(range(50)), queue_size=1)), list(range(50)))


if __name__ == "__main__":
    unittest.main()
