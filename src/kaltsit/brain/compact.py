"""Compaction: turn a finished stretch of dialogue into topics and facts.

One LLM call does the extraction; everything else here is bookkeeping. The exact
words are archived before the active file is trimmed, because summaries are lossy.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence

from kaltsit.brain.base import Brain, Message
from kaltsit.brain.knowledge import FactStore
from kaltsit.brain.store import TurnStore
from kaltsit.brain.topics import TopicStore
from kaltsit.errors import ProviderError

log = logging.getLogger(__name__)

PROMPT = """You are compacting a conversation into long-term memory.
Reply with JSON only, no prose:
{"topics":[{"title":"...","summary":"..."}],"facts":[{"subject":"...","content":"..."}]}

Rules:
- topics cover the dialogue in order; one topic per distinct subject; summary under 60 words.
- facts are durable statements about the user, their work, projects, tools or preferences.
- subject is a short stable key (e.g. "llm_model", "kaltsit_memory"); content is one sentence.
- omit small talk. If nothing is worth keeping, return empty lists."""


def extract(brain: Brain, turns: Sequence[tuple[str, str]]) -> tuple[list[dict], list[dict]]:
    """Ask the brain for topics and facts; tolerate non-JSON replies."""
    transcript = "\n".join(f"User: {user}\nAssistant: {reply}" for user, reply in turns)
    messages: list[Message] = [
        {"role": "system", "content": PROMPT},
        {"role": "user", "content": transcript},
    ]
    try:
        reply = brain.generate(messages)
    except ProviderError as exc:
        log.warning("compaction extraction failed: %s", exc)
        return [], []

    start, end = reply.find("{"), reply.rfind("}")
    if start == -1 or end <= start:
        log.warning("compaction reply was not JSON: %r", reply[:200])
        return [], []
    try:
        data = json.loads(reply[start : end + 1])
    except ValueError:
        log.warning("compaction reply was not valid JSON: %r", reply[:200])
        return [], []

    topics = [
        {"title": str(t["title"]), "summary": str(t["summary"])}
        for t in data.get("topics", [])
        if isinstance(t, dict) and t.get("title") and t.get("summary")
    ]
    facts = [
        {"subject": str(f["subject"]), "content": str(f["content"])}
        for f in data.get("facts", [])
        if isinstance(f, dict) and f.get("subject") and f.get("content")
    ]
    return topics, facts


def compact(
    brain: Brain,
    store: TurnStore,
    topics: TopicStore,
    facts: FactStore,
    *,
    keep_turns: int = 4,
) -> dict[str, int]:
    """Summarize all but the last ``keep_turns`` pairs, archive them, trim the file."""
    turns = store.load()
    if len(turns) <= keep_turns:
        return {"topics": 0, "facts": 0}

    old, keep = turns[:-keep_turns], turns[-keep_turns:]
    topic_rows, fact_rows = extract(brain, old)

    for row in topic_rows:
        topics.add(row["title"], row["summary"])
    for row in fact_rows:
        facts.remember(row["subject"], row["content"])

    store.archive(old)
    store.replace(keep)
    log.info(
        log.info(
            "compacted %d turns into %d topics, %d facts",
            len(old),
            len(topic_rows),
            len(fact_rows),
        )
    )
    return {"topics": len(topic_rows), "facts": len(fact_rows)}
