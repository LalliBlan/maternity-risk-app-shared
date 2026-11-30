"""Local SQLite metadata store, separate from clinical evidence; bounded retention."""
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
from uuid import UUID

from maternal_risk_ai.schemas.diagnostics import DiagnosticEvent, DiagnosticRun

DEFAULT_DIRECTORY = Path(__file__).resolve().parents[3]/'artifacts/diagnostics'


class DiagnosticStore:
    def __init__(self, directory=None, *, retention_days=7, max_runs=100):
        if not 1 <= retention_days <= 365 or not 1 <= max_runs <= 10000:
            raise ValueError('Invalid diagnostic retention configuration')
        self.retention_days, self.max_runs = retention_days, max_runs
        self.directory = Path(directory if directory is not None else DEFAULT_DIRECTORY)
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = self.directory/'diagnostics.sqlite3'
        if self.path.is_symlink():
            raise ValueError('Diagnostic database cannot be a symbolic link')
        with closing(self._connect()) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, updated TEXT NOT NULL, status TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS events (run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE, sequence INTEGER NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(run_id, sequence))')
        self.path.chmod(0o600)

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=2)
        db.execute('PRAGMA foreign_keys=ON')
        db.execute('PRAGMA secure_delete=ON')
        return db

    def append(self, event: DiagnosticEvent):
        event = DiagnosticEvent.model_validate(event.model_dump())
        identifier = str(event.workflow_id)
        with closing(self._connect()) as db, db:
            db.execute('INSERT INTO runs VALUES (?, ?, ?) ON CONFLICT(id) DO UPDATE SET updated=excluded.updated',
                (identifier, event.timestamp.isoformat(), 'started'))
            db.execute('INSERT INTO events VALUES (?, ?, ?)', (identifier, event.sequence, event.model_dump_json()))
            if event.stage == 'workflow' and event.status != 'started':
                db.execute('UPDATE runs SET status=? WHERE id=?', (event.status, identifier))

    def get(self, workflow_id) -> DiagnosticRun | None:
        identifier = str(UUID(str(workflow_id)))
        with closing(self._connect()) as db:
            run = db.execute('SELECT status FROM runs WHERE id=?', (identifier,)).fetchone()
            if run is None:
                return None
            events = tuple(DiagnosticEvent.model_validate_json(row[0]) for row in
                db.execute('SELECT payload FROM events WHERE run_id=? ORDER BY sequence', (identifier,)))
        return DiagnosticRun(workflow_id=identifier, status=run[0], events=events)

    def recent(self):
        with closing(self._connect()) as db:
            return tuple(row[0] for row in db.execute('SELECT id FROM runs ORDER BY updated DESC LIMIT ?', (self.max_runs,)))

    def delete(self, workflow_id):
        with closing(self._connect()) as db, db:
            db.execute('DELETE FROM runs WHERE id=?', (str(UUID(str(workflow_id))),))

    def prune(self, *, now=None):
        now = now or datetime.now(timezone.utc)
        cutoff = (now-timedelta(days=self.retention_days)).isoformat()
        with closing(self._connect()) as db, db:
            db.execute('DELETE FROM runs WHERE updated < ?', (cutoff,))
            db.execute('DELETE FROM runs WHERE id NOT IN (SELECT id FROM runs ORDER BY updated DESC LIMIT ?)', (self.max_runs,))
