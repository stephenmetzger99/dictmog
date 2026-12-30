"""Local SQLite storage for completed dictmog transcriptions."""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True)
class HistoryEntry:
    entry_id: int
    created_at: str
    text: str
    language: str | None
    duration_seconds: float | None


@dataclass(frozen=True)
class CleanupEntry:
    cleanup_id: int
    dictation_id: int
    created_at: str
    text: str
    instructions: str
    model: str


class HistoryStore:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path.expanduser().resolve()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self.lock, self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS dictations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    text TEXT NOT NULL,
                    language TEXT,
                    duration_seconds REAL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_dictations_created_at "
                "ON dictations(created_at DESC)"
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS cleanups (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dictation_id INTEGER NOT NULL REFERENCES dictations(id) ON DELETE CASCADE,
                    created_at TEXT NOT NULL,
                    text TEXT NOT NULL,
                    instructions TEXT NOT NULL DEFAULT '',
                    model TEXT NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_cleanups_dictation_id "
                "ON cleanups(dictation_id, created_at DESC)"
            )

    def add(
        self,
        text: str,
        language: str | None = None,
        duration_seconds: float | None = None,
    ) -> HistoryEntry:
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self.lock, self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO dictations (created_at, text, language, duration_seconds)
                VALUES (?, ?, ?, ?)
                """,
                (created_at, text, language, duration_seconds),
            )
            entry_id = int(cursor.lastrowid)
        return HistoryEntry(entry_id, created_at, text, language, duration_seconds)

    def recent(self, limit: int = 100) -> list[HistoryEntry]:
        with self.lock, self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, created_at, text, language, duration_seconds
                FROM dictations ORDER BY created_at DESC, id DESC LIMIT ?
                """,
                (max(1, min(limit, 1000)),),
            ).fetchall()
        return [self._entry(row) for row in rows]

    def search(self, query: str, limit: int = 100) -> list[HistoryEntry]:
        query = query.strip()
        if not query:
            return self.recent(limit)
        with self.lock, self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, created_at, text, language, duration_seconds
                FROM dictations
                WHERE text LIKE ? COLLATE NOCASE
                ORDER BY created_at DESC, id DESC LIMIT ?
                """,
                (f"%{query}%", max(1, min(limit, 1000))),
            ).fetchall()
        return [self._entry(row) for row in rows]

    def update_text(self, entry_id: int, text: str) -> bool:
        with self.lock, self._connect() as connection:
            cursor = connection.execute(
                "UPDATE dictations SET text = ? WHERE id = ?", (text, entry_id)
            )
            return cursor.rowcount == 1

    def delete(self, entry_id: int) -> None:
        with self.lock, self._connect() as connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("DELETE FROM dictations WHERE id = ?", (entry_id,))

    def delete_all(self) -> None:
        with self.lock, self._connect() as connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("DELETE FROM dictations")

    def add_cleanup(
        self,
        dictation_id: int,
        text: str,
        instructions: str,
        model: str,
    ) -> CleanupEntry | None:
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self.lock, self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO cleanups (dictation_id, created_at, text, instructions, model)
                SELECT id, ?, ?, ?, ? FROM dictations WHERE id = ?
                """,
                (created_at, text, instructions, model, dictation_id),
            )
            if cursor.rowcount == 0:
                return None
            cleanup_id = int(cursor.lastrowid)
        return CleanupEntry(cleanup_id, dictation_id, created_at, text, instructions, model)

    def cleanups_for(self, dictation_id: int) -> list[CleanupEntry]:
        with self.lock, self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, dictation_id, created_at, text, instructions, model
                FROM cleanups WHERE dictation_id = ?
                ORDER BY created_at DESC, id DESC
                """,
                (dictation_id,),
            ).fetchall()
        return [
            CleanupEntry(
                cleanup_id=int(row["id"]),
                dictation_id=int(row["dictation_id"]),
                created_at=str(row["created_at"]),
                text=str(row["text"]),
                instructions=str(row["instructions"]),
                model=str(row["model"]),
            )
            for row in rows
        ]

    @staticmethod
    def _entry(row: sqlite3.Row) -> HistoryEntry:
        return HistoryEntry(
            entry_id=int(row["id"]),
            created_at=str(row["created_at"]),
            text=str(row["text"]),
            language=row["language"],
            duration_seconds=row["duration_seconds"],
        )
