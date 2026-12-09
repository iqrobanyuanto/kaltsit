"""Agent = brain + bounded memory + response validation.

The pipeline talks to this, never to a provider directly.
"""

from __future__ import annotations

import logging

from kaltsit.brain.base import Brain, Message
from kaltsit.brain.compact import compact
from kaltsit.brain.knowledge import FactStore
from kaltsit.brain.memory import ConversationMemory
from kaltsit.brain.persona import build_system_prompt
from kaltsit.brain.store import TurnSink
from kaltsit.brain.topics import TopicStore
from kaltsit.errors import ProviderError

log = logging.getLogger(__name__)


class KaltsitAgent:
    def __init__(
        self,
        brain: Brain,
        memory: ConversationMemory | None = None,
        system_prompt: str | None = None,
        store: TurnSink | None = None,
        topics: TopicStore | None = None,
        facts: FactStore | None = None,
        compact_at_chars: int = 0,
    ) -> None:
        self.brain = brain
        # `or` would be wrong here: ConversationMemory defines __len__, so an
        # empty (but configured) memory is falsy.
        self.memory = memory if memory is not None else ConversationMemory()
        self.system_prompt = system_prompt or build_system_prompt()
        self.store = store
        self.topics = topics
        self.facts = facts
        #: Compact when the active turn file passes this many characters; 0 = never.
        self.compact_at_chars = compact_at_chars

    def respond(self, user_text: str) -> str:
        """Generate a reply, recording the turn only if it succeeded."""
        text = (user_text or "").strip()
        if not text:
            raise ProviderError("cannot respond to empty input")

        messages: list[Message] = [{"role": "system", "content": self._system_for(text)}]
        messages.extend(self.memory.messages())
        messages.append({"role": "user", "content": text})

        # Log the user turn first: a failed generation is still part of the dialogue.
        self._record("user", text)
        reply = self.brain.generate(messages)
        reply = (reply or "").strip()
        if not reply:
            raise ProviderError(f"{self.brain.name} returned an empty response")

        self._record("assistant", reply)
        self.memory.add(text, reply)
        self._maybe_compact()
        return reply

    def _system_for(self, text: str) -> str:
        """Persona plus whatever the stores recall for this turn."""
        parts = [self.system_prompt]
        fact_hits = self.facts.search(text) if self.facts is not None else []
        topic_hits = self.topics.search(text, limit=1) if self.topics is not None else []

        if fact_hits:
            lines = "\n".join(f"- {hit['subject']}: {hit['content']}" for hit in fact_hits)
            parts.append(f"Known facts:\n{lines}")
        if topic_hits:
            parts.append(f"Earlier topic — {topic_hits[0]['title']}: {topic_hits[0]['summary']}")

        # The query is the raw user turn, so this line answers "why did it miss?".
        log.info(
            "recall: query=%r facts=%d topics=%d", text[:80], len(fact_hits), len(topic_hits)
        )
        if fact_hits or topic_hits:
            log.debug(
                "recall hits: facts=%s topics=%s",
                [(hit["subject"], hit["content"]) for hit in fact_hits],
                [(hit["title"], hit["summary"]) for hit in topic_hits],
            )
        return "\n\n".join(parts)

    def _maybe_compact(self) -> None:
        if not self.compact_at_chars or self.store is None:
            return
        if self.topics is None or self.facts is None:
            return
        path = getattr(self.store, "path", None)
        try:
            size = path.stat().st_size if path is not None else 0
        except OSError:
            return
        if size < self.compact_at_chars:
            return
        try:
            compact(
                self.brain,
                self.store,  # type: ignore[arg-type]
                self.topics,
                self.facts,
                keep_turns=max(2, self.memory.max_turns // 2),
            )
        except ProviderError as exc:
            log.warning("compaction skipped: %s", exc)

    def _record(self, role: str, text: str) -> None:
        if self.store is not None:
            self.store.append(role, text)

    def reset(self) -> None:
        self.memory.reset()

    @property
    def use_memory(self) -> bool:
        return len(self.memory) > 0
