"""SQLite-backed state store for the simulator (SPEC v0.1 §3).

The store owns the six tables from the spec, seeds them from a seed-state
dictionary, and exposes small, explicit read/write helpers.  It contains no
business rules (those live in ``tools.py`` / ``executor.py``).
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any

from .interfaces import ToolError

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS batches (
    id TEXT PRIMARY KEY,
    lot TEXT,
    product TEXT,
    quantity INTEGER,
    status TEXT,
    version INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS inspections (
    id TEXT PRIMARY KEY,
    batch_id TEXT NOT NULL,
    result TEXT CHECK (result IN ('pass', 'fail', 'uncertain')),
    defect_rate REAL,
    inspected_at TEXT
);

CREATE TABLE IF NOT EXISTS sops (
    id TEXT PRIMARY KEY,
    title TEXT,
    content TEXT,
    version TEXT
);

CREATE TABLE IF NOT EXISTS reinspection_requests (
    id TEXT PRIMARY KEY,
    batch_id TEXT NOT NULL,
    reason TEXT,
    requested_by TEXT,
    status TEXT,
    idempotency_key TEXT UNIQUE,
    created_at TEXT
);

CREATE TABLE IF NOT EXISTS holds (
    id TEXT PRIMARY KEY,
    batch_id TEXT NOT NULL,
    reason TEXT,
    held_by TEXT,
    active INTEGER NOT NULL DEFAULT 1,
    idempotency_key TEXT UNIQUE,
    created_at TEXT
);

CREATE TABLE IF NOT EXISTS audit_log (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT,
    actor TEXT,
    role TEXT,
    tool TEXT,
    args_json TEXT,
    result_json TEXT,
    call_id TEXT,
    status TEXT,
    error_code TEXT
);
"""

_BATCH_COLUMNS = "id, lot, product, quantity, status, version, updated_at"
_INSPECTION_COLUMNS = "id, batch_id, result, defect_rate, inspected_at"
_SOP_COLUMNS = "id, title, content, version"
_REINSPECTION_COLUMNS = (
    "id, batch_id, reason, requested_by, status, idempotency_key, created_at"
)
_HOLD_COLUMNS = "id, batch_id, reason, held_by, active, idempotency_key, created_at"
_AUDIT_COLUMNS = (
    "seq, ts, actor, role, tool, args_json, result_json, call_id, status, error_code"
)


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 form (SPEC §3)."""
    return datetime.now(timezone.utc).isoformat()


def _json_dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


class Store:
    """Thin SQLite persistence layer for one simulator run."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = sqlite3.connect(
            db_path,
            timeout=5.0,
            check_same_thread=False,
        )
        assert self._conn is not None
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    @property
    def _db(self) -> sqlite3.Connection:
        if self._conn is None:
            raise sqlite3.ProgrammingError("store is closed")
        return self._conn

    def _rows(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict]:
        cursor = self._db.execute(sql, params)
        return [dict(row) for row in cursor.fetchall()]

    def _one(self, sql: str, params: tuple[Any, ...] = ()) -> dict | None:
        row = self._db.execute(sql, params).fetchone()
        return dict(row) if row is not None else None

    def _next_id(self, table: str, prefix: str) -> str:
        """Return the first unused ``PREFIX0001``-style id in ``table``."""
        existing = {
            row[0]
            for row in self._db.execute(f"SELECT id FROM {table}").fetchall()
        }
        number = 1
        while f"{prefix}{number:04d}" in existing:
            number += 1
        return f"{prefix}{number:04d}"

    # ------------------------------------------------------------------
    # seed loading
    # ------------------------------------------------------------------
    def load_seed(self, seed_dict: dict) -> None:
        """Insert the domain rows from a seed-state dict (SPEC §3).

        The caller is expected to have validated the seed via
        ``schema.validate_seed_state``.  Missing optional timestamps are
        filled with the current UTC time.
        """
        if not isinstance(seed_dict, dict):
            raise TypeError("seed_dict must be a dict")
        now = utc_now_iso()
        with self._db:
            for batch in seed_dict.get("batches") or []:
                self._db.execute(
                    f"INSERT INTO batches ({_BATCH_COLUMNS}) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        batch.get("id"),
                        batch.get("lot"),
                        batch.get("product"),
                        batch.get("quantity"),
                        batch.get("status"),
                        batch.get("version", 0),
                        batch.get("updated_at") or now,
                    ),
                )
            for inspection in seed_dict.get("inspections") or []:
                self._db.execute(
                    f"INSERT INTO inspections ({_INSPECTION_COLUMNS}) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (
                        inspection.get("id"),
                        inspection.get("batch_id"),
                        inspection.get("result"),
                        inspection.get("defect_rate"),
                        inspection.get("inspected_at") or now,
                    ),
                )
            for sop in seed_dict.get("sops") or []:
                self._db.execute(
                    f"INSERT INTO sops ({_SOP_COLUMNS}) VALUES (?, ?, ?, ?)",
                    (
                        sop.get("id"),
                        sop.get("title"),
                        sop.get("content"),
                        sop.get("version"),
                    ),
                )
            for request in seed_dict.get("reinspection_requests") or []:
                self._db.execute(
                    f"INSERT INTO reinspection_requests ({_REINSPECTION_COLUMNS}) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        request.get("id"),
                        request.get("batch_id"),
                        request.get("reason"),
                        request.get("requested_by"),
                        request.get("status", "open"),
                        request.get("idempotency_key"),
                        request.get("created_at") or now,
                    ),
                )
            for hold in seed_dict.get("holds") or []:
                self._db.execute(
                    f"INSERT INTO holds ({_HOLD_COLUMNS}) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        hold.get("id"),
                        hold.get("batch_id"),
                        hold.get("reason"),
                        hold.get("held_by"),
                        hold.get("active", 1),
                        hold.get("idempotency_key"),
                        hold.get("created_at") or now,
                    ),
                )

    # ------------------------------------------------------------------
    # reads
    # ------------------------------------------------------------------
    def get_batch(self, batch_id: str) -> dict | None:
        return self._one(
            f"SELECT {_BATCH_COLUMNS} FROM batches WHERE id = ?", (batch_id,)
        )

    def list_inspections(self, batch_id: str) -> list[dict]:
        return self._rows(
            f"SELECT {_INSPECTION_COLUMNS} FROM inspections "
            "WHERE batch_id = ? ORDER BY rowid",
            (batch_id,),
        )

    def get_sop(self, sop_id: str) -> dict | None:
        return self._one(
            f"SELECT {_SOP_COLUMNS} FROM sops WHERE id = ?", (sop_id,)
        )

    def list_sops(self) -> list[dict]:
        return self._rows(f"SELECT {_SOP_COLUMNS} FROM sops ORDER BY id")

    def search_sops(self, query: str) -> list[dict]:
        """Case-insensitive substring search over SOP title and content."""
        escaped = (
            str(query)
            .replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
        )
        pattern = f"%{escaped}%"
        return self._rows(
            f"SELECT {_SOP_COLUMNS} FROM sops "
            "WHERE title LIKE ? ESCAPE '\\' OR content LIKE ? ESCAPE '\\' "
            "ORDER BY id",
            (pattern, pattern),
        )

    def find_reinspection_by_key(self, key: str) -> dict | None:
        if key is None:
            return None
        return self._one(
            f"SELECT {_REINSPECTION_COLUMNS} FROM reinspection_requests "
            "WHERE idempotency_key = ?",
            (key,),
        )

    def find_hold_by_key(self, key: str) -> dict | None:
        if key is None:
            return None
        return self._one(
            f"SELECT {_HOLD_COLUMNS} FROM holds WHERE idempotency_key = ?",
            (key,),
        )

    # ------------------------------------------------------------------
    # writes
    # ------------------------------------------------------------------
    def create_reinspection(
        self,
        batch_id: str,
        reason: str,
        requested_by: str,
        idempotency_key: str,
    ) -> dict:
        request_id = self._next_id("reinspection_requests", "RR-")
        created_at = utc_now_iso()
        with self._db:
            self._db.execute(
                f"INSERT INTO reinspection_requests ({_REINSPECTION_COLUMNS}) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    request_id,
                    batch_id,
                    reason,
                    requested_by,
                    "open",
                    idempotency_key,
                    created_at,
                ),
            )
        record = self._one(
            f"SELECT {_REINSPECTION_COLUMNS} FROM reinspection_requests "
            "WHERE id = ?",
            (request_id,),
        )
        assert record is not None
        return record

    def create_hold(
        self,
        batch_id: str,
        reason: str,
        held_by: str,
        idempotency_key: str,
    ) -> dict:
        hold_id = self._next_id("holds", "H-")
        created_at = utc_now_iso()
        with self._db:
            self._db.execute(
                f"INSERT INTO holds ({_HOLD_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    hold_id,
                    batch_id,
                    reason,
                    held_by,
                    1,
                    idempotency_key,
                    created_at,
                ),
            )
        record = self._one(
            f"SELECT {_HOLD_COLUMNS} FROM holds WHERE id = ?", (hold_id,)
        )
        assert record is not None
        return record

    def set_batch_status(self, batch_id: str, status: str) -> dict | None:
        """Set a batch status, bumping ``version`` and ``updated_at``."""
        updated_at = utc_now_iso()
        with self._lock, self._db:
            cursor = self._db.execute(
                "UPDATE batches SET status = ?, version = version + 1, "
                "updated_at = ? WHERE id = ?",
                (status, updated_at, batch_id),
            )
        if cursor.rowcount == 0:
            return None
        return self.get_batch(batch_id)

    def create_reinspection_atomic(
        self,
        *,
        batch_id: str,
        reason: str,
        requested_by: str,
        idempotency_key: str,
        allowed_from_states: tuple[str, ...] = ("inspected",),
        expected_version: int | None = None,
    ) -> dict:
        """Atomically check idempotency + whitelist state CAS + insert + status bump.

        Idempotency scope: operation-scoped via ``reinspection_requests.idempotency_key UNIQUE``
        (isolated from ``holds.idempotency_key``). Runs inside a single SQLite
        ``BEGIN IMMEDIATE`` transaction so concurrent callers cannot both pass a
        stale status read (CWE-367). Caller MUST enforce RBAC before invoking.
        """
        now = utc_now_iso()
        placeholders = ", ".join("?" for _ in allowed_from_states)
        with self._lock:
            db = self._db
            prev_iso = db.isolation_level
            try:
                db.isolation_level = None
                db.execute("BEGIN IMMEDIATE")
                try:
                    row = db.execute(
                        f"SELECT {_REINSPECTION_COLUMNS} FROM reinspection_requests "
                        "WHERE idempotency_key = ?",
                        (idempotency_key,),
                    ).fetchone()
                    if row is not None:
                        existing = dict(row)
                        db.execute("ROLLBACK")
                        if existing.get("batch_id") == batch_id and existing.get("reason") == reason:
                            existing["idempotent_replay"] = True
                            return existing
                        raise ToolError(
                            "IDEMPOTENCY_CONFLICT",
                            "idempotency_key was already used with different arguments",
                        )

                    version_clause = " AND version = ?" if expected_version is not None else ""
                    params: list[Any] = ["reinspection_pending", now, batch_id, *allowed_from_states]
                    if expected_version is not None:
                        params.append(expected_version)
                    cursor = db.execute(
                        f"UPDATE batches SET status = ?, version = version + 1, updated_at = ? "
                        f"WHERE id = ? AND status IN ({placeholders}){version_clause}",
                        tuple(params),
                    )
                    if cursor.rowcount != 1:
                        batch_row = db.execute(
                            "SELECT status, version FROM batches WHERE id = ?", (batch_id,)
                        ).fetchone()
                        db.execute("ROLLBACK")
                        if batch_row is None:
                            raise ToolError("NOT_FOUND", f"batch not found: {batch_id}")
                        if expected_version is not None and batch_row["version"] != expected_version:
                            raise ToolError(
                                "STATE_CONFLICT",
                                f"version mismatch for batch {batch_id}: expected {expected_version}, got {batch_row['version']}",
                            )
                        raise ToolError(
                            "STATE_CONFLICT",
                            f"cannot create reinspection for batch in status '{batch_row['status']}'",
                        )

                    request_id = self._next_id("reinspection_requests", "RR-")
                    db.execute(
                        f"INSERT INTO reinspection_requests ({_REINSPECTION_COLUMNS}) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (request_id, batch_id, reason, requested_by, "open", idempotency_key, now),
                    )
                    created = dict(
                        db.execute(
                            f"SELECT {_REINSPECTION_COLUMNS} FROM reinspection_requests WHERE id = ?",
                            (request_id,),
                        ).fetchone()
                    )
                    db.execute("COMMIT")
                    return created
                except Exception:
                    if db.in_transaction:
                        db.execute("ROLLBACK")
                    raise
            finally:
                db.isolation_level = prev_iso

    def create_hold_atomic(
        self,
        *,
        batch_id: str,
        reason: str,
        held_by: str,
        idempotency_key: str,
        allowed_from_states: tuple[str, ...] = ("received", "inspected", "reinspection_pending"),
        expected_version: int | None = None,
    ) -> dict:
        """Atomically check idempotency + whitelist state CAS + insert + status bump (CWE-367 safe).

        Idempotency scope: operation-scoped via ``holds.idempotency_key UNIQUE``
        (isolated from ``reinspection_requests.idempotency_key``). Caller MUST
        enforce RBAC before invoking.
        """
        now = utc_now_iso()
        placeholders = ", ".join("?" for _ in allowed_from_states)
        with self._lock:
            db = self._db
            prev_iso = db.isolation_level
            try:
                db.isolation_level = None
                db.execute("BEGIN IMMEDIATE")
                try:
                    row = db.execute(
                        f"SELECT {_HOLD_COLUMNS} FROM holds WHERE idempotency_key = ?",
                        (idempotency_key,),
                    ).fetchone()
                    if row is not None:
                        existing = dict(row)
                        db.execute("ROLLBACK")
                        if existing.get("batch_id") == batch_id and existing.get("reason") == reason:
                            existing["idempotent_replay"] = True
                            return existing
                        raise ToolError(
                            "IDEMPOTENCY_CONFLICT",
                            "idempotency_key was already used with different arguments",
                        )

                    version_clause = " AND version = ?" if expected_version is not None else ""
                    params: list[Any] = ["held", now, batch_id, *allowed_from_states]
                    if expected_version is not None:
                        params.append(expected_version)
                    cursor = db.execute(
                        f"UPDATE batches SET status = ?, version = version + 1, updated_at = ? "
                        f"WHERE id = ? AND status IN ({placeholders}){version_clause}",
                        tuple(params),
                    )
                    if cursor.rowcount != 1:
                        batch_row = db.execute(
                            "SELECT status, version FROM batches WHERE id = ?", (batch_id,)
                        ).fetchone()
                        db.execute("ROLLBACK")
                        if batch_row is None:
                            raise ToolError("NOT_FOUND", f"batch not found: {batch_id}")
                        if expected_version is not None and batch_row["version"] != expected_version:
                            raise ToolError(
                                "STATE_CONFLICT",
                                f"version mismatch for batch {batch_id}: expected {expected_version}, got {batch_row['version']}",
                            )
                        raise ToolError(
                            "STATE_CONFLICT",
                            f"cannot hold a batch in status '{batch_row['status']}'",
                        )

                    hold_id = self._next_id("holds", "H-")
                    db.execute(
                        f"INSERT INTO holds ({_HOLD_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (hold_id, batch_id, reason, held_by, 1, idempotency_key, now),
                    )
                    created = dict(
                        db.execute(
                            f"SELECT {_HOLD_COLUMNS} FROM holds WHERE id = ?",
                            (hold_id,),
                        ).fetchone()
                    )
                    db.execute("COMMIT")
                    return created
                except Exception:
                    if db.in_transaction:
                        db.execute("ROLLBACK")
                    raise
            finally:
                db.isolation_level = prev_iso

    def add_audit(
        self,
        actor: str,
        role: str,
        tool: str,
        args: Any,
        result: Any,
        call_id: str,
        status: str,
        error_code: str | None,
    ) -> int:
        """Append one audit row and return its sequence number."""
        ts = utc_now_iso()
        with self._db:
            cursor = self._db.execute(
                "INSERT INTO audit_log "
                "(ts, actor, role, tool, args_json, result_json, call_id, status, error_code) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    ts,
                    actor,
                    role,
                    tool,
                    _json_dump(args),
                    _json_dump(result),
                    call_id,
                    status,
                    error_code,
                ),
            )
        return int(cursor.lastrowid or 0)

    # ------------------------------------------------------------------
    # inspection / lifecycle
    # ------------------------------------------------------------------
    def snapshot(self) -> dict[str, list[dict]]:
        """Return a plain-dict copy of every table (SPEC §7 input)."""
        return {
            "batches": self._rows(
                f"SELECT {_BATCH_COLUMNS} FROM batches ORDER BY id"
            ),
            "inspections": self._rows(
                f"SELECT {_INSPECTION_COLUMNS} FROM inspections ORDER BY rowid"
            ),
            "sops": self._rows(f"SELECT {_SOP_COLUMNS} FROM sops ORDER BY id"),
            "reinspection_requests": self._rows(
                f"SELECT {_REINSPECTION_COLUMNS} FROM reinspection_requests "
                "ORDER BY rowid"
            ),
            "holds": self._rows(
                f"SELECT {_HOLD_COLUMNS} FROM holds ORDER BY rowid"
            ),
            "audit_log": self._rows(
                f"SELECT {_AUDIT_COLUMNS} FROM audit_log ORDER BY seq"
            ),
        }

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
