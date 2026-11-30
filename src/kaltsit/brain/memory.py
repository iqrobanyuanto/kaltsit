"""Bounded conversation memory.

Replaces the unbounded module-level string. History is kept as real turns and
sent as ``user``/``assistant`` messages, so the model sees dialogue instead of
prose pasted into the system prompt. Old turns are dropped at a turn *and* a
character budget, so the context can never grow without limit.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from kaltsit.brain.base import Message

log = logging.getLogger(__name__)


@dataclass
class ConversationMemory:
    max_turns: int = 8
    max_chars: int = 6000
    _turns: list[tuple[str, str]] = field(default_factory=list)

    def add(self, user: str, assistant: str) -> None:
        self._turns.append((user, assistant))
        self._enforce()

    def messages(self) -> list[Message]:
        """Flatten history into OpenAI-style messages, oldest first."""
        out: list[Message] = []
        for user, assistant in self._turns:
            out.append({"role": "user", "content": user})
            out.append({"role": "assistant", "content": assistant})
        return out

    def reset(self) -> None:
        self._turns.clear()

    def _enforce(self) -> None:
        while len(self._turns) > max(1, self.max_turns):
            self._turns.pop(0)
        while len(self._turns) > 1 and self._size() > self.max_chars:
            dropped = self._turns.pop(0)
            log.debug(
                "Memory budget hit; dropped a turn (%d chars)",
                len(dropped[0]) + len(dropped[1]),
            )

    def _size(self) -> int:
        return sum(len(user) + len(assistant) for user, assistant in self._turns)

    def __len__(self) -> int:
        return len(self._turns)

    @property
    def char_count(self) -> int:
        return self._size()
