import json
import sqlite3
from pathlib import Path
from typing import Optional

DB_PATH = Path(__file__).resolve().parent.parent / "outputs" / "ecg_reports.db"


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_file TEXT NOT NULL,
                report_filename TEXT UNIQUE NOT NULL,
                pages_count INTEGER NOT NULL DEFAULT 0,
                primary_diagnosis TEXT,
                consensus TEXT,
                report_json TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS report_images (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                report_id INTEGER NOT NULL,
                page_number INTEGER NOT NULL,
                image_type TEXT NOT NULL,
                lead_name TEXT,
                file_path TEXT NOT NULL,
                image_bytes BLOB NOT NULL,
                FOREIGN KEY (report_id) REFERENCES reports(id) ON DELETE CASCADE
            );
            """
        )


def save_report(
    source_file: str,
    report_filename: str,
    report_data: dict,
    images: list[dict],
) -> int:
    pages = report_data.get("ecg_reports") or []
    first_page = pages[0] if pages else {}
    primary_diagnosis = first_page.get("primary_diagnosis") or (
        first_page.get("ai_prediction") or {}
    ).get("label")
    consensus = first_page.get("ai_vs_machine_consensus")

    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO reports (source_file, report_filename, pages_count, primary_diagnosis, consensus, report_json)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(report_filename) DO UPDATE SET
                source_file = excluded.source_file,
                pages_count = excluded.pages_count,
                primary_diagnosis = excluded.primary_diagnosis,
                consensus = excluded.consensus,
                report_json = excluded.report_json,
                created_at = CURRENT_TIMESTAMP
            """,
            (
                source_file,
                report_filename,
                len(pages),
                primary_diagnosis,
                consensus,
                json.dumps(report_data),
            ),
        )
        row = conn.execute(
            "SELECT id FROM reports WHERE report_filename = ?", (report_filename,)
        ).fetchone()
        report_id = int(row["id"]) if row else int(cur.lastrowid)

        conn.execute("DELETE FROM report_images WHERE report_id = ?", (report_id,))
        for img in images:
            conn.execute(
                """
                INSERT INTO report_images (report_id, page_number, image_type, lead_name, file_path, image_bytes)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    report_id,
                    img["page_number"],
                    img["image_type"],
                    img.get("lead_name"),
                    img["file_path"],
                    img["image_bytes"],
                ),
            )
    return report_id


def list_reports() -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, source_file, report_filename, pages_count, primary_diagnosis, consensus,
                   strftime('%s', created_at) AS modified_ts
            FROM reports
            ORDER BY id DESC
            """
        ).fetchall()
    return [
        {
            "id": r["id"],
            "filename": r["report_filename"],
            "source_file": r["source_file"],
            "pages_count": r["pages_count"],
            "primary_diagnosis": r["primary_diagnosis"],
            "consensus": r["consensus"],
            "modified_ts": float(r["modified_ts"] or 0),
        }
        for r in rows
    ]


def get_report_by_filename(report_filename: str) -> Optional[dict]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT report_json FROM reports WHERE report_filename = ?",
            (report_filename,),
        ).fetchone()
    if not row:
        return None
    return json.loads(row["report_json"])


def delete_report_by_filename(report_filename: str) -> bool:
    with get_conn() as conn:
        cur = conn.execute(
            "DELETE FROM reports WHERE report_filename = ?",
            (report_filename,),
        )
        return cur.rowcount > 0
