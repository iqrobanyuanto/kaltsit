"""Durable facts: what is true, kept as an append-only chain per subject."""

from __future__ import annotations

import logging
import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

log = logging.getLogger(__name__)

_WORD = re.compile(r"\w+", re.UNICODE)


def match_query(text: str) -> str:
    """FTS5 MATCH from free text: quoted words OR'd, so punctuation cannot error."""
    words = _WORD.findall(text or "")
    return " OR ".join(f'"{word}"' for word in words)


class FactStore:
    """A fact update is a new row whose ``supersedes`` points at the old head.

    Retrieval reads only chain heads, so the newest answer wins and the history
    survives without duplicates.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as db:
            db.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS facts USING fts5("
                "subject, content, created_at UNINDEXED, supersedes UNINDEXED)"
            )

    def add(self, subject: str, content: str, *, supersedes: int | None = None) -> int:
        with sqlite3.connect(self.path) as db:
            cursor = db.execute(
                "INSERT INTO facts(subject, content, created_at, supersedes) VALUES (?, ?, ?, ?)",
                (subject, content, datetime.now(UTC).isoformat(timespec="seconds"), supersedes),
            )
            return int(cursor.lastrowid or 0)

    def head(self, subject: str) -> int | None:
        with sqlite3.connect(self.path) as db:
            row = db.execute(
                "SELECT rowid FROM facts WHERE subject = ? AND rowid NOT IN "
                "(SELECT supersedes FROM facts WHERE supersedes IS NOT NULL) "
                "ORDER BY rowid DESC LIMIT 1",
                (subject,),
            ).fetchone()
        return int(row[0]) if row else None

    def remember(self, subject: str, content: str) -> int:
        """Add a fact, superseding whatever the subject said before."""
        return self.add(subject, content, supersedes=self.head(subject))

    def search(self, text: str, limit: int = 3) -> list[dict[str, object]]:
        query = match_query(text)
        if not query:
            return []
        with sqlite3.connect(self.path) as db:
            rows = db.execute(
                "SELECT rowid, subject, content FROM facts WHERE facts MATCH ? AND rowid NOT IN "
                "(SELECT supersedes FROM facts WHERE supersedes IS NOT NULL) "
                "ORDER BY bm25(facts) LIMIT ?",
                (query, limit),
            ).fetchall()
        hits = [{"id": row[0], "subject": row[1], "content": row[2]} for row in rows]
        log.debug("facts match %r -> %d hit(s): %s", query, len(hits), [h["subject"] for h in hits])
        return hits

    def get(self, subject: str) -> dict[str, object] | None:
        """The newest fact for one subject, or None when the subject is unknown."""
        fact_id = self.head(subject)
        if fact_id is None:
            return None
        with sqlite3.connect(self.path) as db:
            row = db.execute(
                "SELECT rowid, subject, content FROM facts WHERE rowid = ?", (fact_id,)
            ).fetchone()
        return {"id": row[0], "subject": row[1], "content": row[2]} if row else None

    def history(self, subject: str) -> list[dict[str, object]]:
        """Every value ever stored for one subject, newest first."""
        with sqlite3.connect(self.path) as db:
            rows = db.execute(
                "SELECT rowid, subject, content FROM facts WHERE subject = ? ORDER BY rowid DESC",
                (subject,),
            ).fetchall()
        return [{"id": row[0], "subject": row[1], "content": row[2]} for row in rows]

    def count(self) -> int:
        with sqlite3.connect(self.path) as db:
            return int(db.execute("SELECT count(*) FROM facts").fetchone()[0])
