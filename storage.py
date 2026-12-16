from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pipeline import PipelineResult

DB_PATH = Path(__file__).resolve().parent / "reviews.db"
VALID_REVIEW_STATUSES = {"approved", "rejected", "pending_review"}


def _connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    conn = _connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS invoices (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                source_name TEXT NOT NULL,
                raw_text TEXT NOT NULL,
                vendor_name TEXT NOT NULL,
                invoice_number TEXT,
                invoice_date TEXT,
                currency TEXT NOT NULL,
                subtotal REAL NOT NULL,
                tax REAL NOT NULL,
                discount REAL NOT NULL,
                total REAL NOT NULL,
                confidence TEXT NOT NULL,
                model_used TEXT NOT NULL,
                escalated INTEGER NOT NULL,
                validation_passed INTEGER NOT NULL,
                issues_json TEXT NOT NULL,
                extraction_json TEXT NOT NULL,
                cost_usd REAL NOT NULL,
                latency_ms REAL NOT NULL,
                status TEXT NOT NULL,
                reviewer_note TEXT NOT NULL DEFAULT '',
                reviewed_at TEXT
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def save_result(
    source_name: str,
    raw_text: str,
    result: PipelineResult,
    db_path: Path = DB_PATH,
) -> int:
    init_db(db_path)
    ext = result.final_extraction
    val = result.final_validation
    status = "pending_review" if result.needs_human_review else "auto_approved"
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    conn = _connect(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO invoices (
                created_at, source_name, raw_text,
                vendor_name, invoice_number, invoice_date, currency,
                subtotal, tax, discount, total, confidence,
                model_used, escalated, validation_passed,
                issues_json, extraction_json,
                cost_usd, latency_ms, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                source_name,
                raw_text,
                ext.vendor_name,
                ext.invoice_number,
                ext.invoice_date,
                ext.currency,
                ext.subtotal,
                ext.tax,
                ext.discount,
                ext.total,
                ext.confidence,
                result.model_used,
                int(result.escalated),
                int(val.passed),
                json.dumps(val.issues),
                ext.model_dump_json(),
                result.total_cost_usd,
                result.total_latency_ms,
                status,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def _deserialize_row(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data["escalated"] = bool(data["escalated"])
    data["validation_passed"] = bool(data["validation_passed"])
    data["issues"] = json.loads(data.pop("issues_json"))
    data["extraction"] = json.loads(data.pop("extraction_json"))
    return data


def list_invoices(
    status: str | None = None,
    limit: int = 50,
    db_path: Path = DB_PATH,
) -> list[dict[str, Any]]:
    init_db(db_path)
    conn = _connect(db_path)
    try:
        if status and status != "all":
            rows = conn.execute(
                "SELECT * FROM invoices WHERE status = ? ORDER BY id DESC LIMIT ?",
                (status, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM invoices ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [_deserialize_row(r) for r in rows]
    finally:
        conn.close()


def get_invoice(invoice_id: int, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    init_db(db_path)
    conn = _connect(db_path)
    try:
        row = conn.execute("SELECT * FROM invoices WHERE id = ?", (invoice_id,)).fetchone()
        return _deserialize_row(row) if row else None
    finally:
        conn.close()


def update_review_status(
    invoice_id: int,
    status: str,
    reviewer_note: str = "",
    db_path: Path = DB_PATH,
) -> bool:
    if status not in VALID_REVIEW_STATUSES:
        raise ValueError(f"Invalid status '{status}'. Must be one of {VALID_REVIEW_STATUSES}.")
    init_db(db_path)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    conn = _connect(db_path)
    try:
        cur = conn.execute(
            """
            UPDATE invoices
            SET status = ?, reviewer_note = ?, reviewed_at = ?
            WHERE id = ?
            """,
            (status, reviewer_note.strip(), now, invoice_id),
        )
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def get_dashboard_stats(db_path: Path = DB_PATH) -> dict[str, Any]:
    init_db(db_path)
    conn = _connect(db_path)
    try:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_docs,
                COALESCE(SUM(CASE WHEN status = 'auto_approved' THEN 1 ELSE 0 END), 0) AS auto_approved,
                COALESCE(SUM(CASE WHEN status = 'pending_review' THEN 1 ELSE 0 END), 0) AS pending_review,
                COALESCE(SUM(CASE WHEN status = 'approved' THEN 1 ELSE 0 END), 0) AS human_approved,
                COALESCE(SUM(CASE WHEN status = 'rejected' THEN 1 ELSE 0 END), 0) AS human_rejected,
                COALESCE(SUM(escalated), 0) AS escalated_docs,
                COALESCE(ROUND(SUM(cost_usd), 6), 0.0) AS total_cost_usd,
                COALESCE(ROUND(AVG(latency_ms), 1), 0.0) AS avg_latency_ms
            FROM invoices
            """
        ).fetchone()
        return dict(row)
    finally:
        conn.close()