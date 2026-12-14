"""SQLite persistence layer for PhishCheck."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted cleanly."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


@contextmanager
def get_connection(db_path: Path | str) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with row factory enabled."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str) -> None:
    """Create PhishCheck SQLite tables if they do not exist."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS url_checks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                raw_url TEXT NOT NULL,
                normalized_url TEXT NOT NULL,
                registered_domain TEXT NOT NULL,
                rating TEXT NOT NULL,
                risk_score REAL NOT NULL,
                ml_probability REAL NOT NULL,
                summary_headline TEXT NOT NULL,
                anatomy_json TEXT NOT NULL DEFAULT '{}',
                marks_json TEXT NOT NULL DEFAULT '[]',
                top_reasons_json TEXT NOT NULL DEFAULT '[]',
                ml_signals_json TEXT NOT NULL DEFAULT '[]',
                user_feedback TEXT NOT NULL DEFAULT 'none',
                checked_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_url_checks_rating
                ON url_checks(rating);

            CREATE TABLE IF NOT EXISTS model_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_name TEXT NOT NULL,
                total_samples INTEGER NOT NULL,
                train_accuracy REAL NOT NULL,
                test_accuracy REAL NOT NULL,
                precision_score REAL NOT NULL,
                recall_score REAL NOT NULL,
                f1_score REAL NOT NULL,
                feature_importances_json TEXT NOT NULL DEFAULT '[]',
                trained_at TEXT NOT NULL
            );
            """
        )


def save_url_check(db_path: Path | str, result: dict[str, Any]) -> int:
    """Persist a URL inspection result into SQLite and return its row ID."""
    now = utc_now_iso()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO url_checks (
                raw_url, normalized_url, registered_domain, rating, risk_score,
                ml_probability, summary_headline, anatomy_json, marks_json,
                top_reasons_json, ml_signals_json, user_feedback, checked_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'none', ?)
            """,
            (
                result["raw_url"],
                result["normalized_url"],
                result["anatomy"]["registered_domain"],
                result["rating"],
                float(result["risk_score"]),
                float(result["ml_probability"]),
                result["summary_headline"],
                json.dumps(result["anatomy"]),
                json.dumps(result["marks"]),
                json.dumps(result["top_reasons"]),
                json.dumps(result["ml_signals"]),
                now,
            ),
        )
        return int(cursor.lastrowid)


def _deserialize_check(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if not row:
        return None
    item = dict(row)
    for target, col in (
        ("anatomy", "anatomy_json"),
        ("marks", "marks_json"),
        ("top_reasons", "top_reasons_json"),
        ("ml_signals", "ml_signals_json"),
    ):
        try:
            item[target] = json.loads(item.get(col) or ("{}" if target == "anatomy" else "[]"))
        except json.JSONDecodeError:
            item[target] = {} if target == "anatomy" else []
    item["fail_count"] = sum(1 for m in item["marks"] if m.get("status") == "FAIL")
    item["warn_count"] = sum(1 for m in item["marks"] if m.get("status") == "WARN")
    item["pass_count"] = sum(1 for m in item["marks"] if m.get("status") == "PASS")
    return item


def get_url_check(db_path: Path | str, check_id: int) -> dict[str, Any] | None:
    """Retrieve a single stored URL inspection report by ID."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM url_checks WHERE id = ?", (int(check_id),)).fetchone()
    return _deserialize_check(row)


def get_recent_checks(
    db_path: Path | str,
    rating: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Retrieve recent URL inspection history with optional rating filter."""
    where_sql = "WHERE rating = ?" if rating else ""
    params: list[Any] = [rating] if rating else []
    params.append(int(limit))

    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM url_checks {where_sql} ORDER BY id DESC LIMIT ?",
            params,
        ).fetchall()
    return [_deserialize_check(row) for row in rows if row]


def update_feedback(db_path: Path | str, check_id: int, feedback: str) -> None:
    """Record user confirmation or false-alarm feedback on a checked link."""
    if feedback not in {"confirmed_phish", "confirmed_safe", "none"}:
        raise ValueError(f"Invalid feedback value: {feedback}")
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE url_checks SET user_feedback = ? WHERE id = ?",
            (feedback, int(check_id)),
        )


def delete_check(db_path: Path | str, check_id: int) -> None:
    """Delete a check record from history."""
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM url_checks WHERE id = ?", (int(check_id),))


def save_model_run(db_path: Path | str, metrics: dict[str, Any]) -> int:
    """Store Random Forest model training metrics in SQLite."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO model_runs (
                dataset_name, total_samples, train_accuracy, test_accuracy,
                precision_score, recall_score, f1_score, feature_importances_json, trained_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(metrics["dataset_name"]),
                int(metrics["total_samples"]),
                float(metrics["train_accuracy"]),
                float(metrics["test_accuracy"]),
                float(metrics["precision"]),
                float(metrics["recall"]),
                float(metrics["f1"]),
                json.dumps(metrics.get("feature_importances", [])),
                str(metrics.get("trained_at", utc_now_iso())),
            ),
        )
        return int(cursor.lastrowid)


def get_model_runs(db_path: Path | str, limit: int = 10) -> list[dict[str, Any]]:
    """Return recent model training runs."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM model_runs ORDER BY id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    return [dict(r) for r in rows]


def get_stats(db_path: Path | str) -> dict[str, int]:
    """Return aggregate counts across all URL checks."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                COALESCE(SUM(CASE WHEN rating = 'SAFE' THEN 1 ELSE 0 END), 0) AS safe_count,
                COALESCE(SUM(CASE WHEN rating = 'SUSPICIOUS' THEN 1 ELSE 0 END), 0) AS suspicious_count,
                COALESCE(SUM(CASE WHEN rating = 'DANGEROUS' THEN 1 ELSE 0 END), 0) AS dangerous_count
            FROM url_checks
            """
        ).fetchone()
    return {
        "total": int(row["total"]),
        "safe_count": int(row["safe_count"]),
        "suspicious_count": int(row["suspicious_count"]),
        "dangerous_count": int(row["dangerous_count"]),
    }
