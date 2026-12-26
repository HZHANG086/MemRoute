"""Small, transactional event archives. One row per user-defined scope."""

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from memroute.search import bm25


class EventConflict(ValueError):
    """An event ID already has different content."""


class ArchiveFull(ValueError):
    """The local demo's per-scope event limit was reached."""


class Archives:
    """SQLite for one laptop or PostgreSQL using libpq's PG* environment variables."""

    def __init__(self, path, postgres=False):
        self.path = Path(path)
        self.postgres = postgres
        if not postgres:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.transaction() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS mr_archive ("
                "scope TEXT PRIMARY KEY, revision TEXT NOT NULL, events TEXT NOT NULL)"
            )

    @contextmanager
    def transaction(self, write=False):
        if self.postgres:
            import psycopg

            db = psycopg.connect(connect_timeout=3)
        else:
            db = sqlite3.connect(self.path, timeout=5)
        try:
            if write and not self.postgres:
                db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        finally:
            # The driver rolls back an unfinished transaction on close.
            db.close()

    def healthy(self):
        with self.transaction() as db:
            db.execute("SELECT revision FROM mr_archive LIMIT 1")

    def _execute(self, db, sql, params):
        return db.execute(sql.replace("?", "%s") if self.postgres else sql, params)

    def _snapshot(self, db, scope, lock=False):
        sql = "SELECT revision, events FROM mr_archive WHERE scope = ?"
        if self.postgres and lock:
            sql += " FOR UPDATE"
        row = self._execute(db, sql, (scope,)).fetchone()
        return (row[0], json.loads(row[1])) if row else ("empty", [])

    def read(self, scope):
        with self.transaction() as db:
            return self._snapshot(db, scope)

    def append(self, scope, batch):
        """Atomic, idempotent appends. A conflict rejects the whole batch."""
        with self.transaction(write=True) as db:
            self._execute(
                db,
                "INSERT INTO mr_archive(scope,revision,events) VALUES (?, 'empty', '[]') "
                "ON CONFLICT (scope) DO NOTHING",
                (scope,),
            )
            revision, events = self._snapshot(db, scope, lock=True)
            existing = {event["id"]: event for event in events}
            before = len(events)
            for event in batch:
                key = event["id"]
                if key in existing:
                    if existing[key] != event:
                        raise EventConflict
                    continue
                existing[key] = event
                events.append(event)
            if len(events) > 512:
                raise ArchiveFull
            if len(events) > before:
                revision = uuid4().hex
                self._execute(
                    db,
                    "UPDATE mr_archive SET revision = ?, events = ? WHERE scope = ?",
                    (revision, json.dumps(events), scope),
                )
            return {"revision": revision, "added": len(events) - before, "total": len(events)}


def active_at(events, day):
    """Authoritative records win, then effective day and arrival order, in that order."""
    winners = {}
    for event in events:
        if event["day"] > day:
            continue
        rank = (event["source"] == "owner", event["day"])
        previous = winners.get(event["key"])
        if previous is None or rank >= previous[0]:
            winners[event["key"]] = rank, event
    return [winners[key][1] for key in sorted(winners)]


def lexical_rank(query, active, k):
    """Keep withdrawals available as evidence. Never return zero-overlap fillers."""
    texts = [
        event["key"] + " " + (event["value"] if event["value"] is not None else "withdrawn")
        for event in active
    ]
    return [(i, score) for i, score in bm25(query, texts)[:k] if score > 0]
