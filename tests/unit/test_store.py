"""The append-only turn store: one continuous memory, no sessions."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from kaltsit.brain.store import TurnStore


class TestTurnStore(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.path = self.dir / "memory.jsonl"
        self.store = TurnStore(self.path)

    def read(self):
        return [json.loads(line) for line in self.path.read_text().splitlines()]

    def test_appends_one_json_object_per_turn(self):
        self.store.append("user", "hello")
        self.store.append("assistant", "hi")

        records = self.read()
        self.assertEqual([r["role"] for r in records], ["user", "assistant"])
        self.assertEqual([r["text"] for r in records], ["hello", "hi"])
        self.assertEqual([sorted(r) for r in records], [["role", "text", "ts"]] * 2)

    def test_appending_never_truncates_history(self):
        for i in range(3):
            self.store.append("user", f"turn {i}")
        self.assertEqual(len(self.read()), 3)
        self.assertEqual(self.read()[0]["text"], "turn 0")

    def test_creates_missing_parent_directories(self):
        nested = self.dir / "data" / "deep" / "memory.jsonl"
        TurnStore(nested).append("user", "hi")
        self.assertTrue(nested.is_file())

    def test_keeps_non_ascii_readable(self):
        self.store.append("user", "kenapa kok gitu — émoji ✅")
        self.assertIn("émoji ✅", self.path.read_text())

    def test_tail_returns_pairs_oldest_first(self):
        for i in range(3):
            self.store.append("user", f"q{i}")
            self.store.append("assistant", f"a{i}")
        self.assertEqual(self.store.tail(max_turns=8), [("q0", "a0"), ("q1", "a1"), ("q2", "a2")])

    def test_tail_keeps_only_the_last_n_turns(self):
        for i in range(5):
            self.store.append("user", f"q{i}")
            self.store.append("assistant", f"a{i}")
        self.assertEqual(self.store.tail(max_turns=2), [("q3", "a3"), ("q4", "a4")])

    def test_tail_drops_an_unanswered_user_turn(self):
        self.store.append("user", "q0")
        self.store.append("assistant", "a0")
        self.store.append("user", "lost")
        self.assertEqual(self.store.tail(), [("q0", "a0")])

    def test_tail_skips_malformed_lines(self):
        self.store.append("user", "q0")
        self.path.write_text(self.path.read_text() + "{not json\n")
        self.store.append("assistant", "a0")
        self.assertEqual(self.store.tail(), [("q0", "a0")])

    def test_tail_of_missing_file_is_empty(self):
        self.assertEqual(TurnStore(self.dir / "nope.jsonl").tail(), [])

    def test_tail_is_bounded_by_turn_count_only(self):
        for _ in range(4):
            self.store.append("user", "x" * 40)
            self.store.append("assistant", "y" * 40)
        self.assertEqual(len(self.store.tail(max_turns=3)), 3)

    def test_write_failure_is_logged_not_raised(self):
        blocker = self.dir / "blocked"
        blocker.mkdir()
        (blocker / "memory.jsonl").mkdir()  # a directory where the file should be

        with self.assertLogs("kaltsit.brain.store", level="WARNING"):
            TurnStore(blocker / "memory.jsonl").append("user", "hi")


class TestStats(unittest.TestCase):
    def test_counts_turns_chars_summary_and_archive(self):
        import tempfile
        from pathlib import Path

        store = TurnStore(Path(tempfile.mkdtemp()) / "memory.jsonl")
        store.append("user", "hello")
        store.append("assistant", "hi there")
        store.replace([("hello", "hi there")], summary="we said hello")

        stats = store.stats()
        self.assertEqual(stats["turns"], 1)
        self.assertEqual(stats["message_chars"], len("hello") + len("hi there"))
        self.assertEqual(stats["summary_chars"], len("we said hello"))
        self.assertGreater(stats["file_chars"], stats["message_chars"])
        self.assertEqual(stats["archive_bytes"], 0)


class TestMemoryReport(unittest.TestCase):
    def test_report_names_the_file_and_the_numbers(self):
        import tempfile
        from pathlib import Path

        from kaltsit.cli import memory_report

        path = Path(tempfile.mkdtemp()) / "memory.jsonl"
        store = TurnStore(path)
        store.append("user", "hello")
        store.append("assistant", "hi")

        report = memory_report(path)
        self.assertIn(str(path), report)
        self.assertIn("turns         1", report)
        self.assertIn("message chars 7", report)
        self.assertIn("summary chars 0", report)


if __name__ == "__main__":
    unittest.main()
