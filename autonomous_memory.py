"""SQLite conversation memory and human-reviewed continual-learning queue."""
from __future__ import annotations
import json
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional


class AutonomousMemory:
    def __init__(self, db_path: str = "data/agi_memory.sqlite3"):
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        self._memory_conn: Optional[sqlite3.Connection] = None
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._db() as c:
            c.executescript(
                "CREATE TABLE IF NOT EXISTS conversations(id INTEGER PRIMARY KEY, conversation_id TEXT, role TEXT, content TEXT, created REAL); "
                "CREATE TABLE IF NOT EXISTS memories(id INTEGER PRIMARY KEY, user_key TEXT, content TEXT, importance REAL DEFAULT .5, created REAL, updated REAL); "
                "CREATE TABLE IF NOT EXISTS feedback(id INTEGER PRIMARY KEY, prompt TEXT, preferred_response TEXT, rating INTEGER, status TEXT DEFAULT 'pending', created REAL);"
            )

    @contextmanager
    def _db(self) -> Generator[sqlite3.Connection, None, None]:
        with self._lock:
            if self.db_path == ":memory:":
                if self._memory_conn is None:
                    self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False)
                with self._memory_conn:
                    yield self._memory_conn
                return
            conn = sqlite3.connect(self.db_path, timeout=30.0)
            try:
                conn.execute("PRAGMA busy_timeout=30000")
                conn.execute("PRAGMA journal_mode=WAL")
                with conn:
                    yield conn
            finally:
                conn.close()

    def close(self) -> None:
        """Explicit hook for resource cleanup."""
        with self._lock:
            if self._memory_conn is not None:
                self._memory_conn.close()
                self._memory_conn = None

    def add_turn(self, conversation_id: str, role: str, content: str) -> None:
        if role not in {"user", "assistant", "system"}:
            raise ValueError("Invalid role")
        with self._db() as c:
            c.execute(
                "INSERT INTO conversations VALUES(NULL,?,?,?,?)",
                (str(conversation_id), role, str(content), time.time()),
            )

    def recent_context(self, conversation_id: str, limit: int = 12) -> List[Dict[str, str]]:
        with self._db() as c:
            rows = c.execute(
                "SELECT role,content FROM conversations WHERE conversation_id=? ORDER BY id DESC LIMIT ?",
                (str(conversation_id), int(limit)),
            ).fetchall()
        return [{"role": r, "content": t} for r, t in reversed(rows)]

    def remember(self, user_key: str, content: str, importance: float = 0.5) -> None:
        if not str(content).strip():
            raise ValueError("Memory cannot be empty")
        now = time.time()
        with self._db() as c:
            c.execute(
                "INSERT INTO memories(user_key,content,importance,created,updated) VALUES(?,?,?,?,?)",
                (str(user_key), str(content), max(0.0, min(1.0, float(importance))), now, now),
            )

    def retrieve(self, user_key: str, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        terms = set(re.findall(r"\w+", str(query or "").lower()))
        if not terms:
            return []
        with self._db() as c:
            rows = c.execute(
                "SELECT id,content,importance FROM memories WHERE user_key=? ORDER BY updated DESC LIMIT 500",
                (str(user_key),),
            ).fetchall()
        scored = []
        for mid, content, importance in rows:
            words = set(re.findall(r"\w+", content.lower()))
            overlap = len(terms & words)
            if overlap == 0:
                continue
            score = overlap / max(1, len(terms | words)) + float(importance) * 0.05
            scored.append((score, mid, content))
        return [
            {"id": i, "content": t, "score": s}
            for s, i, t in sorted(scored, reverse=True)[: max(1, int(limit))]
        ]

    def delete_memory(self, memory_id: int, user_key: str) -> None:
        with self._db() as c:
            c.execute(
                "DELETE FROM memories WHERE id=? AND user_key=?",
                (int(memory_id), str(user_key)),
            )

    def submit_feedback(self, prompt: str, preferred_response: str, rating: int = 1) -> None:
        if not prompt.strip() or not preferred_response.strip():
            raise ValueError("Prompt and response are required")
        with self._db() as c:
            c.execute(
                "INSERT INTO feedback(prompt,preferred_response,rating,status,created) VALUES(?,?,?,'pending',?)",
                (prompt, preferred_response, int(rating), time.time()),
            )

    def review_feedback(self, status: str = "pending", limit: int = 100) -> List[Dict[str, Any]]:
        with self._db() as c:
            rows = c.execute(
                "SELECT id,prompt,preferred_response,rating,status FROM feedback WHERE status=? ORDER BY id LIMIT ?",
                (status, int(limit)),
            ).fetchall()
        return [
            dict(id=r[0], user_text=r[1], response=r[2], rating=r[3], status=r[4])
            for r in rows
        ]

    def approve_feedback(self, feedback_id: int) -> None:
        with self._db() as c:
            c.execute(
                "UPDATE feedback SET status='approved' WHERE id=? AND status='pending'",
                (int(feedback_id),),
            )

    def export_approved(self, path: str | Path) -> int:
        rows = self.review_feedback("approved", 100000)
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(
                    json.dumps(
                        {
                            "user_text": r["user_text"],
                            "response": r["response"],
                            "source": "reviewed_user_feedback",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        return len(rows)
