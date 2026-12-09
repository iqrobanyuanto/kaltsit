"""Plain data shared by the transport and brain layers, free of SDK types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

#: One chat message in the canonical OpenAI shape. A plain dict because tool
#: messages carry extra keys (``tool_call_id``, ``tool_calls``).
Message = dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    """One function the model wants executed, exactly as the API described it."""

    id: str
    name: str
    arguments: str  # raw JSON string


@dataclass(frozen=True)
class Completion:
    """The minimal shape every provider is normalized into."""

    text: str
    model: str | None = None
    finish_reason: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
