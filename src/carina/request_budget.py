"""Atomic request budgets for caller-approved collection tasks."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import json
from pathlib import Path
import re
import sqlite3
import uuid

from carina import common as sec, store


TASK_SCHEMA = "carina-collection-task-1.0"
INCREASE_SCHEMA = "carina-request-budget-increase-1.0"
AUDIT_SCHEMA = "carina-request-budget-audit-1.0"
TASK_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}")
DB_PATH = "runs/request-budgets.sqlite"


class BudgetError(ValueError):
    """An invalid task, decision, or request-budget transition."""


class BudgetExhausted(BudgetError):
    """The approved task has no remaining request attempts."""


def normalize_task(value: dict, expected_scope_sha256: str) -> dict:
    required = {
        "schema", "task_id", "scope_sha256", "request_limit", "storage_limit_bytes",
        "decision_id", "decision_sha256", "approved_at",
    }
    if not isinstance(value, dict) or set(value) != required:
        raise BudgetError("Unexpected collection-task fields")
    if value.get("schema") != TASK_SCHEMA or not TASK_ID.fullmatch(str(value.get("task_id", ""))):
        raise BudgetError("Invalid collection task")
    if value.get("scope_sha256") != expected_scope_sha256:
        raise BudgetError("Collection-task scope mismatch")
    for field in ("scope_sha256", "decision_sha256"):
        sec.identity(str(value[field]))
    if not isinstance(value["request_limit"], int) or value["request_limit"] < 1:
        raise BudgetError("Invalid request budget")
    if not isinstance(value["storage_limit_bytes"], int) or value["storage_limit_bytes"] < 1:
        raise BudgetError("Invalid storage budget")
    stamp = datetime.fromisoformat(str(value["approved_at"]).replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise BudgetError("Collection-task approval lacks timezone")
    return {key: value[key] for key in sorted(value)}


def _connect(root: Path) -> sqlite3.Connection:
    path = store.path_for(Path(root), DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30, isolation_level=None)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS tasks (
          task_id TEXT PRIMARY KEY,
          scope_sha256 TEXT NOT NULL,
          request_limit INTEGER NOT NULL,
          storage_limit_bytes INTEGER NOT NULL,
          decision_id TEXT NOT NULL,
          decision_sha256 TEXT NOT NULL,
          approved_at TEXT NOT NULL,
          status TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS revisions (
          decision_sha256 TEXT PRIMARY KEY,
          task_id TEXT NOT NULL,
          predecessor_decision_sha256 TEXT,
          request_limit INTEGER NOT NULL,
          approved_at TEXT NOT NULL,
          decision_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS attempts (
          attempt_id TEXT PRIMARY KEY,
          task_id TEXT NOT NULL,
          run_id TEXT NOT NULL,
          source_url TEXT NOT NULL,
          authorized_at TEXT NOT NULL,
          outcome TEXT NOT NULL,
          outcome_at TEXT,
          receipt_json TEXT
        );
        CREATE TABLE IF NOT EXISTS object_reservations (
          task_id TEXT NOT NULL,
          source_sha256 TEXT NOT NULL,
          compressed_bytes INTEGER NOT NULL,
          PRIMARY KEY (task_id, source_sha256)
        );
        """
    )
    return connection


@contextmanager
def _transaction(connection: sqlite3.Connection):
    connection.execute("BEGIN IMMEDIATE")
    try:
        yield
    except Exception:
        connection.execute("ROLLBACK")
        raise
    else:
        connection.execute("COMMIT")


def register(root: Path, task: dict) -> None:
    connection = _connect(root)
    try:
        with _transaction(connection):
            row = connection.execute(
                "SELECT scope_sha256, request_limit, storage_limit_bytes, decision_sha256 "
                "FROM tasks WHERE task_id = ?", (task["task_id"],)
            ).fetchone()
            if row is None:
                connection.execute(
                    "INSERT INTO tasks VALUES (?, ?, ?, ?, ?, ?, ?, 'ACTIVE')",
                    (
                        task["task_id"], task["scope_sha256"], task["request_limit"],
                        task["storage_limit_bytes"], task["decision_id"],
                        task["decision_sha256"], task["approved_at"],
                    ),
                )
                connection.execute(
                    "INSERT INTO revisions VALUES (?, ?, NULL, ?, ?, ?)",
                    (
                        task["decision_sha256"], task["task_id"], task["request_limit"],
                        task["approved_at"], sec.encoded(task).decode().strip(),
                    ),
                )
            elif row != (
                task["scope_sha256"], task["request_limit"], task["storage_limit_bytes"],
                task["decision_sha256"],
            ):
                raise BudgetError("Collection task conflicts with the registered decision")
    finally:
        connection.close()


def increase(root: Path, decision: dict) -> None:
    required = {
        "schema", "task_id", "scope_sha256", "request_limit", "decision_id",
        "decision_sha256", "predecessor_decision_sha256", "approved_at", "rationale",
    }
    if not isinstance(decision, dict) or set(decision) != required:
        raise BudgetError("Unexpected budget-increase fields")
    if decision.get("schema") != INCREASE_SCHEMA:
        raise BudgetError("Invalid budget-increase decision")
    sec.identity(decision["scope_sha256"])
    sec.identity(decision["decision_sha256"])
    sec.identity(decision["predecessor_decision_sha256"])
    connection = _connect(root)
    try:
        with _transaction(connection):
            row = connection.execute(
                "SELECT scope_sha256, request_limit, decision_sha256 FROM tasks WHERE task_id = ?",
                (decision["task_id"],),
            ).fetchone()
            if row is None:
                raise BudgetError("Unknown collection task")
            if row[0] != decision["scope_sha256"] or row[2] != decision["predecessor_decision_sha256"]:
                raise BudgetError("Budget increase does not extend the current decision")
            if not isinstance(decision["request_limit"], int) or decision["request_limit"] <= row[1]:
                raise BudgetError("Budget increase must raise the request ceiling")
            connection.execute(
                "INSERT INTO revisions VALUES (?, ?, ?, ?, ?, ?)",
                (
                    decision["decision_sha256"], decision["task_id"],
                    decision["predecessor_decision_sha256"], decision["request_limit"],
                    decision["approved_at"], sec.encoded(decision).decode().strip(),
                ),
            )
            connection.execute(
                "UPDATE tasks SET request_limit = ?, decision_id = ?, decision_sha256 = ?, "
                "approved_at = ?, status = 'ACTIVE' WHERE task_id = ?",
                (
                    decision["request_limit"], decision["decision_id"],
                    decision["decision_sha256"], decision["approved_at"], decision["task_id"],
                ),
            )
    finally:
        connection.close()


def authorize(root: Path, task_id: str, run_id: str, source_url: str) -> str:
    attempt_id = str(uuid.uuid4())
    connection = _connect(root)
    exhausted = False
    try:
        with _transaction(connection):
            row = connection.execute(
                "SELECT request_limit FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            if row is None:
                raise BudgetError("Unknown collection task")
            used = connection.execute(
                "SELECT COUNT(*) FROM attempts WHERE task_id = ?", (task_id,)
            ).fetchone()[0]
            if used >= row[0]:
                connection.execute(
                    "UPDATE tasks SET status = 'BLOCKED_BUDGET_EXHAUSTED' WHERE task_id = ?",
                    (task_id,),
                )
                exhausted = True
            else:
                connection.execute(
                    "INSERT INTO attempts VALUES (?, ?, ?, ?, ?, 'AUTHORIZED', NULL, NULL)",
                    (attempt_id, task_id, run_id, source_url, sec.now()),
                )
    finally:
        connection.close()
    if exhausted:
        raise BudgetExhausted("REQUEST_BUDGET_EXHAUSTED")
    return attempt_id


def record_outcome(root: Path, attempt_id: str, outcome: str, receipt: dict | None) -> None:
    connection = _connect(root)
    try:
        with _transaction(connection):
            changed = connection.execute(
                "UPDATE attempts SET outcome = ?, outcome_at = ?, receipt_json = ? "
                "WHERE attempt_id = ? AND outcome = 'AUTHORIZED'",
                (
                    outcome, sec.now(),
                    sec.encoded(receipt).decode().strip() if receipt is not None else None,
                    attempt_id,
                ),
            ).rowcount
            if changed != 1:
                raise BudgetError("Unknown or finalized request attempt")
    finally:
        connection.close()


def reserve_object(root: Path, task_id: str, digest: str, compressed_bytes: int) -> None:
    """Reserve storage before publishing an object. Interrupted writes keep the reservation."""
    sec.identity(digest)
    if type(compressed_bytes) is not int or compressed_bytes < 1:
        raise BudgetError("Invalid compressed object size")
    connection = _connect(root)
    try:
        with _transaction(connection):
            limit = connection.execute(
                "SELECT storage_limit_bytes FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            if limit is None:
                raise BudgetError("Unknown collection task")
            existing = connection.execute(
                "SELECT compressed_bytes FROM object_reservations WHERE task_id = ? AND source_sha256 = ?",
                (task_id, digest),
            ).fetchone()
            if existing is not None:
                if existing[0] != compressed_bytes:
                    raise BudgetError("Conflicting compressed object reservation")
                return
            used = connection.execute(
                "SELECT COALESCE(SUM(compressed_bytes), 0) FROM object_reservations WHERE task_id = ?",
                (task_id,),
            ).fetchone()[0]
            if used + compressed_bytes > limit[0]:
                raise BudgetError("SEC source task compressed storage limit exceeded")
            connection.execute(
                "INSERT INTO object_reservations VALUES (?, ?, ?)", (task_id, digest, compressed_bytes)
            )
    finally:
        connection.close()


def reserved_bytes(root: Path, task_id: str) -> int:
    connection = _connect(root)
    try:
        return connection.execute(
            "SELECT COALESCE(SUM(compressed_bytes), 0) FROM object_reservations WHERE task_id = ?",
            (task_id,),
        ).fetchone()[0]
    finally:
        connection.close()


def audit(root: Path, task_id: str) -> dict:
    connection = _connect(root)
    connection.row_factory = sqlite3.Row
    try:
        task = connection.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
        if task is None:
            raise BudgetError("Unknown collection task")
        attempts = [dict(row) for row in connection.execute(
            "SELECT * FROM attempts WHERE task_id = ? ORDER BY authorized_at, attempt_id",
            (task_id,),
        )]
        revisions = [dict(row) for row in connection.execute(
            "SELECT * FROM revisions WHERE task_id = ? ORDER BY approved_at, decision_sha256",
            (task_id,),
        )]
    finally:
        connection.close()
    return {
        "schema": AUDIT_SCHEMA,
        "task": dict(task),
        "attempts": attempts,
        "revisions": revisions,
        "attempts_consumed": len(attempts),
        "remaining": max(0, int(task["request_limit"]) - len(attempts)),
    }
