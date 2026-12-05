
import sqlite3
import json
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent

# Database file path
DATABASE_PATH = PROJECT_ROOT / "fraudgraph_cases.db"


def get_connection():
    """Connect to the FraudGraph SQLite database."""
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def initialize_database():
    """Initialize the FraudGraph database and cases table."""

    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS cases (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                case_id TEXT UNIQUE NOT NULL,
                transaction_id TEXT,
                step INTEGER,
                transaction_type TEXT,
                amount REAL,
                name_orig TEXT,
                name_dest TEXT,
                fraud_probability REAL,
                risk_level TEXT,
                status TEXT DEFAULT 'Pending',
                investigator_notes TEXT DEFAULT '',
                alert_data_json TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()

    print("FraudGraph database and cases table initialized successfully!")


def save_case(alert):
    """Permanently save a fraud alert into the cases table."""

    with get_connection() as conn:
        conn.execute("""
            INSERT OR IGNORE INTO cases (
                case_id,
                transaction_id,
                step,
                transaction_type,
                amount,
                name_orig,
                name_dest,
                fraud_probability,
                risk_level,
                status,
                investigator_notes,
                alert_data_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            str(alert.get("case_id", "")),
            str(alert.get("transaction_id", "")),
            alert.get("step"),
            alert.get("type"),
            alert.get("amount"),
            alert.get("nameOrig"),
            alert.get("nameDest"),
            alert.get("fraud_probability"),
            alert.get("risk_level"),
            alert.get("status", "Pending"),
            alert.get("investigator_notes", ""),
            json.dumps(alert, default=str)
        ))
        conn.commit()


def save_cases(alerts):
    """Permanently save multiple fraud alerts."""

    for alert in alerts:
        save_case(alert)

    print(f"{len(alerts)} alerts processed for permanent storage.")


def get_all_cases():
    """Retrieve all permanently stored cases."""

    with get_connection() as conn:
        rows = conn.execute("""
            SELECT * FROM cases
            ORDER BY created_at DESC
        """).fetchall()

    return [dict(row) for row in rows]


def update_case_status(case_id, new_status):
    """Permanently update the status of a case."""

    allowed_statuses = [
        "Pending",
        "Investigating",
        "Escalated",
        "Resolved"
    ]

    if new_status not in allowed_statuses:
        raise ValueError("Invalid case status.")

    with get_connection() as conn:
        cursor = conn.execute("""
            UPDATE cases
            SET status = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE case_id = ?
        """, (new_status, case_id))

        conn.commit()

        return cursor.rowcount > 0


def update_case_notes(case_id, new_notes):
    """Permanently update investigator notes for a case."""

    with get_connection() as conn:
        cursor = conn.execute("""
            UPDATE cases
            SET investigator_notes = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE case_id = ?
        """, (str(new_notes), case_id))

        conn.commit()

        return cursor.rowcount > 0


def get_case_by_id(case_id):
    """Retrieve a specific case using its case ID."""

    with get_connection() as conn:
        row = conn.execute("""
            SELECT * FROM cases
            WHERE case_id = ?
        """, (case_id,)).fetchone()

    return dict(row) if row else None


def get_cases_by_status(status):
    """Retrieve cases filtered by investigation status."""

    allowed_statuses = [
        "Pending",
        "Investigating",
        "Escalated",
        "Resolved"
    ]

    if status not in allowed_statuses:
        raise ValueError("Invalid case status.")

    with get_connection() as conn:
        rows = conn.execute("""
            SELECT * FROM cases
            WHERE status = ?
            ORDER BY created_at DESC
        """, (status,)).fetchall()

    return [dict(row) for row in rows]

if __name__ == "__main__":
    initialize_database()
