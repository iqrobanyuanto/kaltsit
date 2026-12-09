"""System prompt assembly. The text itself lives in :mod:`kaltsit.brain.prompts`."""

from __future__ import annotations

from kaltsit.brain.prompts import MEMORY_NOTE, PERSONA

#: Kept as module-level aliases so existing imports keep working.
MEMORY_INSTRUCTION = MEMORY_NOTE


def build_system_prompt(
    persona: str = PERSONA,
    memory_instruction: str = MEMORY_INSTRUCTION,
) -> str:
    return f"{persona}\n\n{memory_instruction}"
