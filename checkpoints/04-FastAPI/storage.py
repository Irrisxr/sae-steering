"""SQLite-хранилище пользовательских расчётов."""

import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path


class ExperimentStore:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path, timeout=5)) as connection, connection:
            connection.row_factory = sqlite3.Row
            yield connection

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS experiments (
                    id TEXT PRIMARY KEY,
                    dataset_version TEXT NOT NULL,
                    owner TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('running', 'completed', 'failed')),
                    info TEXT NOT NULL,
                    prompt_ids TEXT NOT NULL,
                    metrics TEXT
                )
            """)
            # Файл БД обслуживает один процесс. Оставшийся running означает прерванный расчёт.
            connection.execute("UPDATE experiments SET status = 'failed' WHERE status = 'running'")

    def check(self) -> None:
        with self.connect() as connection:
            connection.execute("SELECT id FROM experiments LIMIT 1").fetchone()

    def list_infos(self, dataset_version: str) -> list[sqlite3.Row]:
        with self.connect() as connection:
            return connection.execute(
                "SELECT info, status FROM experiments WHERE dataset_version = ? ORDER BY rowid",
                (dataset_version,),
            ).fetchall()

    def get(self, run_id: str, dataset_version: str) -> sqlite3.Row | None:
        with self.connect() as connection:
            return connection.execute(
                "SELECT * FROM experiments WHERE id = ? AND dataset_version = ?",
                (run_id, dataset_version),
            ).fetchone()

    def insert(
        self, run_id: str, dataset_version: str, owner: str, info: str, prompt_ids: str
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO experiments (id, dataset_version, owner, status, info, prompt_ids)
                   VALUES (?, ?, ?, 'running', ?, ?)""",
                (run_id, dataset_version, owner, info, prompt_ids),
            )

    def finish(self, run_id: str, metrics: str | None) -> None:
        status = "completed" if metrics is not None else "failed"
        with self.connect() as connection:
            connection.execute(
                "UPDATE experiments SET status = ?, metrics = ? WHERE id = ? AND status = 'running'",
                (status, metrics, run_id),
            )

    def delete(self, run_id: str, owner: str, dataset_version: str) -> bool:
        with self.connect() as connection:
            result = connection.execute(
                """DELETE FROM experiments
                   WHERE id = ? AND owner = ? AND dataset_version = ? AND status != 'running'""",
                (run_id, owner, dataset_version),
            )
            return result.rowcount == 1
