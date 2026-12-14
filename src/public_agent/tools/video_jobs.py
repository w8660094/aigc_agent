"""Durable I2V submission state, local to the requested output directory."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing, contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Callable, Optional


# The gateway also serves callers without a tool registry. Scope cost reporting
# to one invocation without adding parameters to third-party client signatures.
video_meter: ContextVar[Optional[Callable[[str], float]]] = ContextVar("video_meter", default=None)


class VideoJob:
    def __init__(self, output_path: str | Path):
        self.output = Path(output_path).expanduser().resolve()
        self.db = self.output.with_name(".video_jobs.sqlite3")

    @contextmanager
    def _transaction(self):
        self.db.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS pending (
                    name TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, model TEXT NOT NULL,
                    task_id TEXT, completed INTEGER NOT NULL DEFAULT 0, download_sha256 TEXT
                )
            """)
            yield conn

    @classmethod
    def pending_names(cls, directory: Path) -> set[str]:
        job = cls(directory / "unused")
        if not job.db.exists():
            return set()
        with job._transaction() as conn:
            return {row[0] for row in conn.execute("SELECT name FROM pending")}

    def pending_model(self) -> Optional[str]:
        if not self.db.exists():
            return None
        with self._transaction() as conn:
            row = conn.execute("SELECT model FROM pending WHERE name=?", (self.output.name,)).fetchone()
            return row[0] if row else None

    def reserve(self, endpoint: str, payload: dict) -> Optional[str]:
        # Persist intent *before* POST. Never store prompts, frame URLs or credentials.
        digest = hashlib.sha256(json.dumps([endpoint, payload], sort_keys=True).encode()).hexdigest()
        with self._transaction() as conn:
            row = conn.execute("SELECT fingerprint, task_id FROM pending WHERE name=?", (self.output.name,)).fetchone()
            if row:
                if row[0] != digest:
                    raise RuntimeError("Unresolved video job has different input; reconcile it before reusing this output")
                if not row[1]:
                    raise RuntimeError("Video submission status unknown; verify the original job before resubmitting")
                return row[1]
            conn.execute("INSERT INTO pending(name, fingerprint, model) VALUES(?,?,?)",
                         (self.output.name, digest, payload["model"]))
            return None

    def accepted(self, task_id: str) -> None:
        with self._transaction() as conn:
            updated = conn.execute("UPDATE pending SET task_id=? WHERE name=? AND task_id IS NULL",
                                   (task_id, self.output.name))
            if not updated.rowcount:
                raise RuntimeError("Video reservation changed during submission; verify the task before retrying")

    def completed(self, task_id: str) -> bool:
        # A resumed download must not bill the same remote completion again.
        with self._transaction() as conn:
            row = conn.execute("SELECT completed FROM pending WHERE name=? AND task_id=?",
                               (self.output.name, task_id)).fetchone()
            if not row:
                raise RuntimeError("Video reservation changed during polling")
            conn.execute("UPDATE pending SET completed=1 WHERE name=?", (self.output.name,))
            return not row[0]

    def failed(self, task_id: str) -> None:
        with self._transaction() as conn:
            removed = conn.execute("DELETE FROM pending WHERE name=? AND task_id=? AND completed=0",
                                   (self.output.name, task_id))
            if not removed.rowcount:
                raise RuntimeError("Conflicting video status; verify the original task before retrying")

    def downloaded(self, task_id: str, content: bytes) -> None:
        with self._transaction() as conn:
            conn.execute("UPDATE pending SET download_sha256=? WHERE name=? AND task_id=?",
                         (hashlib.sha256(content).hexdigest(), self.output.name, task_id))

    def can_postprocess(self, task_id: str) -> bool:
        with self._transaction() as conn:
            row = conn.execute("SELECT download_sha256 FROM pending WHERE name=? AND task_id=?",
                               (self.output.name, task_id)).fetchone()
        if not row or not row[0] or not self.output.is_file():
            return False
        with self.output.open("rb") as raw:
            digest = hashlib.sha256()
            for block in iter(lambda: raw.read(1024 * 1024), b""):
                digest.update(block)
            return digest.hexdigest() == row[0]

    def clear(self, task_id: Optional[str]) -> None:
        with self._transaction() as conn:
            conn.execute("DELETE FROM pending WHERE name=? AND task_id IS ?", (self.output.name, task_id))
