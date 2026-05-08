"""
memory/context_store.py
SQLite-backed store for tickets, interactions, and customers.
Provides the shared memory layer accessible by all agents.
"""

import sqlite3
import json
from datetime import datetime
from typing import Optional
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config


class ContextStore:
    def __init__(self, db_path: str = config.SQLITE_DB_PATH):
        self.db_path = db_path

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    # ── Schema ────────────────────────────────────────────────────────────────

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript("""
            CREATE TABLE IF NOT EXISTS customers (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                email           TEXT UNIQUE NOT NULL,
                name            TEXT DEFAULT '',
                frustration_score REAL DEFAULT 0.0,
                history_summary TEXT DEFAULT '',
                last_seen       TEXT
            );

            CREATE TABLE IF NOT EXISTS tickets (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                customer_id INTEGER REFERENCES customers(id),
                channel     TEXT DEFAULT 'form',
                raw_text    TEXT NOT NULL,
                category    TEXT DEFAULT '',
                priority    TEXT DEFAULT 'normal',
                status      TEXT DEFAULT 'open',
                created_at  TEXT
            );

            CREATE TABLE IF NOT EXISTS interactions (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_id   INTEGER REFERENCES tickets(id),
                agent_name  TEXT NOT NULL,
                input_text  TEXT,
                output_text TEXT,
                timestamp   TEXT
            );
            """)

    # ── Customer helpers ──────────────────────────────────────────────────────

    def upsert_customer(self, email: str, name: str = "") -> int:
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO customers (email, name, last_seen)
                   VALUES (?, ?, ?)
                   ON CONFLICT(email) DO UPDATE SET
                       name = COALESCE(NULLIF(excluded.name,''), name),
                       last_seen = excluded.last_seen""",
                (email, name, datetime.utcnow().isoformat()),
            )
            row = conn.execute("SELECT id FROM customers WHERE email=?", (email,)).fetchone()
            return row["id"]

    def get_customer(self, email: str) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM customers WHERE email=?", (email,)
            ).fetchone()
            return dict(row) if row else None

    def update_customer_frustration(self, customer_id: int, new_score: float) -> None:
        """Rolling average of the last 5 scores."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT frustration_score FROM customers WHERE id=?", (customer_id,)
            ).fetchone()
            old = row["frustration_score"] if row else 0.0
            avg = round((old * 0.6 + new_score * 0.4), 2)
            conn.execute(
                "UPDATE customers SET frustration_score=?, last_seen=? WHERE id=?",
                (avg, datetime.utcnow().isoformat(), customer_id),
            )

    def update_customer_summary(self, customer_id: int, summary: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE customers SET history_summary=? WHERE id=?",
                (summary, customer_id),
            )

    def get_recent_frustration_avg(self, customer_id: int) -> tuple[float, int]:
        """Returns (avg_score, ticket_count) for last 5 tickets."""
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT i.output_text FROM interactions i
                   JOIN tickets t ON t.id = i.ticket_id
                   WHERE t.customer_id=? AND i.agent_name='sentiment_escalation'
                   ORDER BY i.timestamp DESC LIMIT 5""",
                (customer_id,),
            ).fetchall()
        scores = []
        for r in rows:
            try:
                data = json.loads(r["output_text"])
                scores.append(data.get("frustration_score", 0))
            except Exception:
                pass
        if not scores:
            return 0.0, 0
        return round(sum(scores) / len(scores), 2), len(scores)

    # ── Ticket helpers ────────────────────────────────────────────────────────

    def create_ticket(
        self,
        customer_id: int,
        raw_text: str,
        channel: str = "form",
        category: str = "",
        priority: str = "normal",
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """INSERT INTO tickets (customer_id, channel, raw_text, category, priority, status, created_at)
                   VALUES (?, ?, ?, ?, ?, 'open', ?)""",
                (customer_id, channel, raw_text, category, priority, datetime.utcnow().isoformat()),
            )
            return cur.lastrowid

    def update_ticket(self, ticket_id: int, **kwargs) -> None:
        allowed = {"category", "priority", "status"}
        updates = {k: v for k, v in kwargs.items() if k in allowed}
        if not updates:
            return
        set_clause = ", ".join(f"{k}=?" for k in updates)
        with self._connect() as conn:
            conn.execute(
                f"UPDATE tickets SET {set_clause} WHERE id=?",
                (*updates.values(), ticket_id),
            )

    def get_ticket(self, ticket_id: int) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM tickets WHERE id=?", (ticket_id,)).fetchone()
            return dict(row) if row else None

    # ── Interaction helpers ───────────────────────────────────────────────────

    def log_interaction(
        self,
        ticket_id: int,
        agent_name: str,
        input_text: str,
        output_text: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO interactions (ticket_id, agent_name, input_text, output_text, timestamp)
                   VALUES (?, ?, ?, ?, ?)""",
                (ticket_id, agent_name, input_text, output_text, datetime.utcnow().isoformat()),
            )

    def get_interactions(self, ticket_id: int) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM interactions WHERE ticket_id=? ORDER BY timestamp",
                (ticket_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    # ── Stats ─────────────────────────────────────────────────────────────────

    def get_stats(self) -> dict:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) as c FROM tickets").fetchone()["c"]
            resolved = conn.execute(
                "SELECT COUNT(*) as c FROM tickets WHERE status='resolved'"
            ).fetchone()["c"]
            escalated = conn.execute(
                "SELECT COUNT(*) as c FROM tickets WHERE status='escalated'"
            ).fetchone()["c"]
            customers = conn.execute("SELECT COUNT(*) as c FROM customers").fetchone()["c"]
        return {
            "total_tickets": total,
            "resolved": resolved,
            "escalated": escalated,
            "customers": customers,
        }
