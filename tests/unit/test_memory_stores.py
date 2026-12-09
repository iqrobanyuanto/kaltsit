"""Stores under the agent: topics, facts, compaction, retrieval."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from kaltsit.brain.agent import KaltsitAgent
from kaltsit.brain.compact import compact, extract
from kaltsit.brain.knowledge import FactStore
from kaltsit.brain.store import TurnStore
from kaltsit.brain.topics import TopicStore
from kaltsit.errors import ProviderError


class FakeBrain:
    name = "fake"

    def __init__(self, replies=None):
        self.replies = list(replies or ["ok"])
        self.calls: list[list[dict]] = []

    def generate(self, messages):
        self.calls.append([dict(m) for m in messages])
        return self.replies.pop(0) if self.replies else ""


class Temp(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.store = TurnStore(self.dir / "memory.jsonl")
        # Both stores share one file; two FTS5 tables inside it.
        self.db = self.dir / "memory.db"
        self.topics = TopicStore(self.db)
        self.facts = FactStore(self.db)

    def seed(self, count):
        for i in range(count):
            self.store.append("user", f"question {i}")
            self.store.append("assistant", f"answer {i}")


class TestTopicStore(Temp):
    def test_add_and_search(self):
        self.topics.add("Kafka migration", "Moved cx-backend consumers to the new cluster")
        hits = self.topics.search("what about kafka?")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["title"], "Kafka migration")

    def test_punctuation_does_not_break_match(self):
        self.topics.add("Kaltsit memory", "one continuous pool")
        self.assertEqual(len(self.topics.search('memory?! "quoted" (paren)')), 1)

    def test_empty_query_returns_nothing(self):
        self.topics.add("x", "y")
        self.assertEqual(self.topics.search("?!"), [])


class TestFactStore(Temp):
    def test_remember_supersedes_the_previous_value(self):
        first = self.facts.remember("llm_model", "uses DeepSeek")
        second = self.facts.remember("llm_model", "uses Claude")

        self.assertIsNotNone(first)
        self.assertEqual(self.facts.head("llm_model"), second)
        hits = self.facts.search("which model?")
        self.assertEqual([h["content"] for h in hits], ["uses Claude"])

    def test_old_value_is_kept_but_not_returned(self):
        self.facts.remember("editor", "nvim")
        self.facts.remember("editor", "helix")
        self.assertEqual(self.facts.count(), 2)
        self.assertEqual([h["content"] for h in self.facts.search("editor")], ["helix"])


class TestExtraction(unittest.TestCase):
    def test_parses_json_even_with_surrounding_prose(self):
        brain = FakeBrain(
            [
                'sure: {"topics":[{"title":"T","summary":"S"}],'
                '"facts":[{"subject":"k","content":"v"}]} trailing'
            ]
        )
        topics, facts = extract(brain, [("q", "a")])
        self.assertEqual(topics, [{"title": "T", "summary": "S"}])
        self.assertEqual(facts, [{"subject": "k", "content": "v"}])

    def test_non_json_reply_yields_nothing(self):
        self.assertEqual(extract(FakeBrain(["no idea"]), [("q", "a")]), ([], []))

    def test_provider_error_yields_nothing(self):
        class Boom(FakeBrain):
            def generate(self, messages):
                raise ProviderError("down")

        self.assertEqual(extract(Boom(), [("q", "a")]), ([], []))

    def test_malformed_entries_are_dropped(self):
        brain = FakeBrain(
            ['{"topics":[{"title":"T"},{"summary":"no title"}],"facts":[{"subject":"k"}]}']
        )
        topics, facts = extract(brain, [("q", "a")])
        self.assertEqual(topics, [])
        self.assertEqual(facts, [])


class TestCompaction(Temp):
    def test_old_turns_become_topics_and_facts_and_are_archived(self):
        self.seed(6)
        brain = FakeBrain(
            [
                json.dumps(
                    {
                        "topics": [{"title": "Kafka", "summary": "talked about consumers"}],
                        "facts": [{"subject": "project", "content": "works on cx-backend"}],
                    }
                )
            ]
        )

        result = compact(brain, self.store, self.topics, self.facts, keep_turns=2)

        self.assertEqual(result, {"topics": 1, "facts": 1})
        self.assertEqual(self.topics.count(), 1)
        self.assertEqual(self.facts.count(), 1)
        self.assertEqual(len(self.store.load()), 2)
        archived = (self.dir / "memory-archive.jsonl").read_text().splitlines()
        self.assertEqual(len(archived), 8)  # 4 pairs x 2 lines

    def test_nothing_to_compact_when_turns_fit(self):
        self.seed(2)
        brain = FakeBrain()
        self.assertEqual(
            compact(brain, self.store, self.topics, self.facts, keep_turns=4),
            {"topics": 0, "facts": 0},
        )
        self.assertEqual(brain.calls, [])
        self.assertEqual(len(self.store.load()), 2)


class TestAgentMemory(Temp):
    def agent(self, brain, **kwargs):
        return KaltsitAgent(
            brain,
            store=self.store,
            topics=self.topics,
            facts=self.facts,
            **kwargs,
        )

    def test_recalled_facts_and_topics_reach_the_system_prompt(self):
        self.facts.remember("llm_model", "uses deepseek-v4.1-flash")
        self.topics.add("Kafka migration", "moved consumers to the new cluster")
        brain = FakeBrain(["sure"])
        self.agent(brain).respond("how is the kafka thing going with the model?")

        system = brain.calls[0][0]["content"]
        self.assertIn("Known facts", system)
        self.assertIn("deepseek-v4.1-flash", system)
        self.assertIn("Earlier topic — Kafka migration", system)

    def test_prompt_is_persona_only_for_unrelated_text(self):
        brain = FakeBrain(["sure"])
        self.agent(brain).respond("hello there")
        self.assertNotIn("Known facts", brain.calls[0][0]["content"])

    def test_compaction_runs_once_the_file_is_large_enough(self):
        self.seed(6)
        brain = FakeBrain(
            ["ok", json.dumps({"topics": [{"title": "T", "summary": "S"}], "facts": []})]
        )
        agent = self.agent(brain, compact_at_chars=1)
        agent.respond("another")

        self.assertEqual(self.topics.count(), 1)
        self.assertLessEqual(len(self.store.load()), 5)


if __name__ == "__main__":
    unittest.main()
