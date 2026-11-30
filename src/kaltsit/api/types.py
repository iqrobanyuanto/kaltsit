"""Plain data shared by the transport and brain layers, free of SDK types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict


class Message(TypedDict):
    """One chat message in the canonical OpenAI-style shape."""

    role: str
    content: str


@dataclass(frozen=True)
class Completion:
    """The minimal shape every provider is normalized into."""

    text: str
    model: str | None = None
    finish_reason: str | None = None
