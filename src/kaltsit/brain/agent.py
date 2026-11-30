"""Agent = brain + bounded memory + response validation.

The pipeline talks to this, never to a provider directly.
"""

from __future__ import annotations

import logging

from kaltsit.brain.base import Brain, Message
from kaltsit.brain.memory import ConversationMemory
from kaltsit.brain.persona import build_system_prompt
from kaltsit.errors import ProviderError

log = logging.getLogger(__name__)


class KaltsitAgent:
    def __init__(
        self,
        brain: Brain,
        memory: ConversationMemory | None = None,
        system_prompt: str | None = None,
    ) -> None:
        self.brain = brain
        # `or` would be wrong here: ConversationMemory defines __len__, so an
        # empty (but configured) memory is falsy.
        self.memory = memory if memory is not None else ConversationMemory()
        self.system_prompt = system_prompt or build_system_prompt()

    def respond(self, user_text: str) -> str:
        """Generate a reply, recording the turn only if it succeeded."""
        text = (user_text or "").strip()
        if not text:
            raise ProviderError("cannot respond to empty input")

        messages: list[Message] = [{"role": "system", "content": self.system_prompt}]
        messages.extend(self.memory.messages())
        messages.append({"role": "user", "content": text})

        reply = self.brain.generate(messages)
        reply = (reply or "").strip()
        if not reply:
            raise ProviderError(f"{self.brain.name} returned an empty response")

        self.memory.add(text, reply)
        return reply

    def reset(self) -> None:
        self.memory.reset()

    @property
    def use_memory(self) -> bool:
        return len(self.memory) > 0
