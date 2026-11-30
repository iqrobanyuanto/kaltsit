"""Shared message-shaping helpers."""

from __future__ import annotations

import unittest

from kaltsit.brain.base import split_system


class TestSplitSystem(unittest.TestCase):
    def test_separates_system(self):
        system, conversation = split_system(
            [
                {"role": "system", "content": "be cold"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hey"},
                {"role": "user", "content": "again"},
            ]
        )
        self.assertEqual(system, "be cold")
        self.assertEqual([m["role"] for m in conversation], ["user", "assistant", "user"])

    def test_multiple_system_messages_are_joined(self):
        system, _ = split_system(
            [
                {"role": "system", "content": "a"},
                {"role": "system", "content": "b"},
                {"role": "user", "content": "hi"},
            ]
        )
        self.assertEqual(system, "a\n\nb")

    def test_no_system(self):
        system, conversation = split_system([{"role": "user", "content": "hi"}])
        self.assertEqual(system, "")
        self.assertEqual(len(conversation), 1)

    def test_conversation_is_a_copy(self):
        messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]
        _, conversation = split_system(messages)
        conversation[0]["content"] = "mutated"
        self.assertEqual(messages[1]["content"], "hi")

    def test_empty(self):
        self.assertEqual(split_system([]), ("", []))


if __name__ == "__main__":
    unittest.main()
