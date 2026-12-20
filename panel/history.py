"""Durable launch metadata and policy aliases next to the panel's logs.

Aliases belong to an absolute experiment path so --project and the legacy
wrist library can each have independent names. Never modify a training run
to store panel preferences.

The old panel reused numeric suffixes across sessions, even for different
scripts. Keep the whole URL id as the key and allocate above the largest
suffix in a write transaction. Old command echoes lost argument boundaries
and project identity, so they are for display only.
"""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from panel.registry import REPO_ROOT, ScriptSpec

EXIT_PREFIX = "panel: process exited with code "


class PanelHistory:
    def __init__(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.directory = directory
        self.database = directory / "runs.sqlite3"
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    number INTEGER NOT NULL,
                    project TEXT,
                    title TEXT NOT NULL,
                    argv TEXT NOT NULL,
                    form TEXT,
                    started_at REAL NOT NULL,
                    stream_port INTEGER,
                    stop_requested INTEGER NOT NULL DEFAULT 0,
                    returncode INTEGER
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS policy_aliases (
                    folder TEXT PRIMARY KEY,
                    aliases TEXT NOT NULL
                )
            """)
            self._import_logs(db)

    def aliases(self) -> dict[Path, list[str]]:
        with closing(sqlite3.connect(self.database)) as db:
            return {Path(folder): json.loads(names) for folder, names in
                    db.execute("SELECT folder, aliases FROM policy_aliases")}

    def set_aliases(self, folder: Path, names: list[str]) -> None:
        with closing(sqlite3.connect(self.database)) as db, db:
            if names:
                db.execute("INSERT OR REPLACE INTO policy_aliases VALUES (?, ?)",
                           (str(folder), json.dumps(names)))
            else:
                db.execute("DELETE FROM policy_aliases WHERE folder = ?", (str(folder),))

    def _import_logs(self, db: sqlite3.Connection) -> None:
        known = {row[0] for row in db.execute("SELECT run_id FROM runs")}
        for path in self.directory.glob("*-*.log"):
            match = re.fullmatch(r"[a-zA-Z0-9_-]+-([0-9]{1,18})", path.stem)
            if not match or path.stem in known or path.is_symlink() or not path.is_file():
                continue
            with path.open("rb") as log:
                header = log.readline().decode(errors="replace").rstrip()
                if not header.startswith("$ "):
                    continue
                log.seek(max(0, path.stat().st_size - 128))
                tail = log.read().decode(errors="replace")
            exit_match = re.search(r"^" + EXIT_PREFIX + r"(-?\d{1,10})\n?\Z", tail, re.MULTILINE)
            db.execute("""
                INSERT INTO runs (run_id, number, title, argv, started_at, returncode)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (path.stem, int(match[1]), "Archived log", json.dumps([header[2:]]),
                  path.stat().st_mtime, int(exit_match[1]) if exit_match else None))

    def load(self) -> list[sqlite3.Row]:
        with closing(sqlite3.connect(self.database)) as db:
            db.row_factory = sqlite3.Row
            return db.execute("SELECT * FROM runs").fetchall()

    def reserve(self, spec: ScriptSpec, argv: list[str], values: dict[str, str],
                started_at: float, stream_port: int | None) -> str:
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            number, = db.execute("SELECT COALESCE(MAX(number), 0) + 1 FROM runs").fetchone()
            # A truncated old log may have no command header to import.
            while (self.directory / f"{spec.id}-{number}.log").exists():
                number += 1
            run_id = f"{spec.id}-{number}"
            db.execute("""
                INSERT INTO runs (run_id, number, project, title, argv, form, started_at, stream_port)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (run_id, number, str(REPO_ROOT), spec.title, json.dumps(argv),
                  json.dumps(values), started_at, stream_port))
            return run_id

    def request_stop(self, run_id: str) -> None:
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("UPDATE runs SET stop_requested = 1 WHERE run_id = ?", (run_id,))

    def finish(self, run_id: str, code: int) -> None:
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("UPDATE runs SET returncode = ? WHERE run_id = ?", (code, run_id))
