"""Component 4: Feedback Engine.

Collects user ratings, emotion corrections, and preferred/rejected response pairs
in SQLite, supports human curation (approve/reject), and exports datasets directly
compatible with Stage 2 LoRA fine-tuning (`finetune_lora.py`) and DPO/RLHF.
"""
from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Sequence

from affective_ann_core import RECEPTOR_NAMES


def _normalize_h_state(h_state: Any) -> Optional[List[float]]:
    if h_state is None:
        return None
    if isinstance(h_state, dict):
        vec = [float(h_state.get(name, 0.0)) for name in RECEPTOR_NAMES]
        return vec
    if isinstance(h_state, (list, tuple)) and len(h_state) == 8:
        return [float(x) for x in h_state]
    return None


class FeedbackEngine:
    """SQLite-backed Feedback Engine for ratings, preference pairs, and training exports."""

    def __init__(self, db_path: str | Path = "data/feedback_engine.sqlite3") -> None:
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        self._memory_conn: Optional[sqlite3.Connection] = None
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._db() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS feedback_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT DEFAULT 'default',
                    user_key TEXT DEFAULT 'local_user',
                    prompt TEXT NOT NULL,
                    response TEXT,
                    preferred_response TEXT,
                    rejected_response TEXT,
                    rating INTEGER DEFAULT 0,
                    is_positive INTEGER DEFAULT 1,
                    detected_emotion TEXT,
                    corrected_emotion TEXT,
                    h_state_json TEXT,
                    tags_json TEXT,
                    status TEXT DEFAULT 'pending',
                    notes TEXT DEFAULT '',
                    created REAL NOT NULL,
                    updated REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_fb_status ON feedback_records(status, id);
                """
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
        """Close persistent in-memory SQLite connection if open."""
        with self._lock:
            if self._memory_conn is not None:
                self._memory_conn.close()
                self._memory_conn = None

    @staticmethod
    def _row_to_dict(row: tuple) -> Dict[str, Any]:
        return {
            "id": int(row[0]),
            "conversation_id": row[1],
            "user_key": row[2],
            "prompt": row[3],
            "response": row[4],
            "preferred_response": row[5],
            "rejected_response": row[6],
            "rating": int(row[7]),
            "is_positive": bool(row[8]),
            "detected_emotion": row[9],
            "corrected_emotion": row[10],
            "h_state": json.loads(row[11]) if row[11] else None,
            "tags": json.loads(row[12]) if row[12] else [],
            "status": row[13],
            "notes": row[14],
            "created": row[15],
            "updated": row[16],
        }

    # ------------------------------------------------------------------
    # Collection
    # ------------------------------------------------------------------

    def record_rating(
        self,
        prompt: str,
        response: str,
        rating: int = 1,
        is_positive: Optional[bool] = None,
        conversation_id: str = "default",
        user_key: str = "local_user",
        detected_emotion: Optional[str] = None,
        corrected_emotion: Optional[str] = None,
        h_state: Optional[Sequence[float] | Dict[str, float]] = None,
        tags: Optional[List[str]] = None,
        notes: str = "",
        status: str = "pending",
    ) -> Dict[str, Any]:
        p_clean = str(prompt or "").strip()
        r_clean = str(response or "").strip()
        if not p_clean or not r_clean:
            raise ValueError("prompt and response must be non-empty")

        rating_int = int(rating)
        pos = bool(is_positive) if is_positive is not None else (rating_int > 0)
        is_explicit_neg = (is_positive is False) or (is_positive is None and rating_int < 0)
        pref_resp = r_clean if pos else None
        rej_resp = r_clean if is_explicit_neg else None
        norm_h = _normalize_h_state(h_state)
        now = time.time()
        st = status if status in {"pending", "approved", "rejected"} else "pending"

        with self._db() as conn:
            cur = conn.execute(
                """
                INSERT INTO feedback_records(
                    conversation_id, user_key, prompt, response,
                    preferred_response, rejected_response, rating, is_positive,
                    detected_emotion, corrected_emotion, h_state_json, tags_json,
                    status, notes, created, updated
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(conversation_id),
                    str(user_key),
                    p_clean,
                    r_clean,
                    pref_resp,
                    rej_resp,
                    rating_int,
                    1 if pos else 0,
                    detected_emotion,
                    corrected_emotion,
                    json.dumps(norm_h) if norm_h is not None else None,
                    json.dumps(list(tags or [])),
                    st,
                    str(notes),
                    now,
                    now,
                ),
            )
            row_id = int(cur.lastrowid)
            row = conn.execute(
                "SELECT * FROM feedback_records WHERE id=?", (row_id,)
            ).fetchone()
        return self._row_to_dict(row)

    def record_preference_pair(
        self,
        prompt: str,
        preferred_response: str,
        rejected_response: str,
        rating: int = 1,
        conversation_id: str = "default",
        user_key: str = "local_user",
        detected_emotion: Optional[str] = None,
        corrected_emotion: Optional[str] = None,
        h_state: Optional[Sequence[float] | Dict[str, float]] = None,
        tags: Optional[List[str]] = None,
        notes: str = "",
        status: str = "pending",
    ) -> Dict[str, Any]:
        p_clean = str(prompt or "").strip()
        pref = str(preferred_response or "").strip()
        rej = str(rejected_response or "").strip()
        if not p_clean or not pref or not rej:
            raise ValueError("prompt, preferred_response, and rejected_response must be non-empty")

        norm_h = _normalize_h_state(h_state)
        now = time.time()
        st = status if status in {"pending", "approved", "rejected"} else "pending"

        with self._db() as conn:
            cur = conn.execute(
                """
                INSERT INTO feedback_records(
                    conversation_id, user_key, prompt, response,
                    preferred_response, rejected_response, rating, is_positive,
                    detected_emotion, corrected_emotion, h_state_json, tags_json,
                    status, notes, created, updated
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(conversation_id),
                    str(user_key),
                    p_clean,
                    pref,
                    pref,
                    rej,
                    int(rating),
                    1,
                    detected_emotion,
                    corrected_emotion,
                    json.dumps(norm_h) if norm_h is not None else None,
                    json.dumps(list(tags or [])),
                    st,
                    str(notes),
                    now,
                    now,
                ),
            )
            row_id = int(cur.lastrowid)
            row = conn.execute(
                "SELECT * FROM feedback_records WHERE id=?", (row_id,)
            ).fetchone()
        return self._row_to_dict(row)

    # ------------------------------------------------------------------
    # Review & Curation
    # ------------------------------------------------------------------

    def list_feedback(
        self, status: Optional[str] = None, limit: int = 100
    ) -> List[Dict[str, Any]]:
        safe_limit = max(1, min(500, int(limit)))
        with self._db() as conn:
            if status is not None:
                rows = conn.execute(
                    "SELECT * FROM feedback_records WHERE status=? ORDER BY id DESC LIMIT ?",
                    (str(status), safe_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM feedback_records ORDER BY id DESC LIMIT ?",
                    (safe_limit,),
                ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def approve_feedback(self, feedback_id: int) -> bool:
        with self._db() as conn:
            cur = conn.execute(
                "UPDATE feedback_records SET status='approved', updated=? WHERE id=?",
                (time.time(), int(feedback_id)),
            )
        return cur.rowcount > 0

    def reject_feedback(self, feedback_id: int) -> bool:
        with self._db() as conn:
            cur = conn.execute(
                "UPDATE feedback_records SET status='rejected', updated=? WHERE id=?",
                (time.time(), int(feedback_id)),
            )
        return cur.rowcount > 0

    def get_statistics(self) -> Dict[str, Any]:
        with self._db() as conn:
            total = conn.execute("SELECT COUNT(*) FROM feedback_records").fetchone()[0]
            pending = conn.execute(
                "SELECT COUNT(*) FROM feedback_records WHERE status='pending'"
            ).fetchone()[0]
            approved = conn.execute(
                "SELECT COUNT(*) FROM feedback_records WHERE status='approved'"
            ).fetchone()[0]
            rejected_status = conn.execute(
                "SELECT COUNT(*) FROM feedback_records WHERE status='rejected'"
            ).fetchone()[0]
            positive = conn.execute(
                "SELECT COUNT(*) FROM feedback_records WHERE is_positive=1"
            ).fetchone()[0]
            negative = conn.execute(
                "SELECT COUNT(*) FROM feedback_records WHERE is_positive=0"
            ).fetchone()[0]
            pairs = conn.execute(
                "SELECT COUNT(*) FROM feedback_records WHERE preferred_response IS NOT NULL AND rejected_response IS NOT NULL"
            ).fetchone()[0]
        return {
            "total": int(total),
            "pending": int(pending),
            "approved": int(approved),
            "rejected_status": int(rejected_status),
            "positive": int(positive),
            "negative": int(negative),
            "preference_pairs": int(pairs),
        }

    # ------------------------------------------------------------------
    # Exporters for Training
    # ------------------------------------------------------------------

    @staticmethod
    def _atomic_write_jsonl(dest: Path, lines: List[str]) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=".export_", suffix=".tmp", dir=str(dest.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                for line in lines:
                    f.write(line)
            os.replace(tmp_path, dest)
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise

    def export_sft_jsonl(
        self, output_path: str | Path, approved_only: bool = True
    ) -> int:
        """Export positive/preferred rows atomically for LoRA fine-tuning (`finetune_lora.py`)."""
        dest = Path(output_path)
        with self._db() as conn:
            if approved_only:
                rows = conn.execute(
                    "SELECT * FROM feedback_records WHERE status='approved' ORDER BY id"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM feedback_records WHERE status != 'rejected' ORDER BY id"
                ).fetchall()

        lines: List[str] = []
        for raw in rows:
            rec = self._row_to_dict(raw)
            target_resp = rec["preferred_response"] or (
                rec["response"] if rec["is_positive"] else None
            )
            if not target_resp:
                continue
            payload: Dict[str, Any] = {
                "user_text": rec["prompt"],
                "response": target_resp,
                "source": "feedback_engine",
            }
            if rec["h_state"] is not None:
                payload["h_state"] = rec["h_state"]
            if rec["detected_emotion"]:
                payload["detected_emotion"] = rec["detected_emotion"]
            lines.append(json.dumps(payload, ensure_ascii=False) + "\n")
        self._atomic_write_jsonl(dest, lines)
        return len(lines)

    def export_preference_pairs_jsonl(
        self, output_path: str | Path, approved_only: bool = True
    ) -> int:
        """Export chosen/rejected preference pairs atomically for DPO/RLHF training."""
        dest = Path(output_path)
        with self._db() as conn:
            where = (
                "preferred_response IS NOT NULL AND rejected_response IS NOT NULL AND status='approved'"
                if approved_only
                else "preferred_response IS NOT NULL AND rejected_response IS NOT NULL AND status != 'rejected'"
            )
            rows = conn.execute(
                f"SELECT * FROM feedback_records WHERE {where} ORDER BY id"
            ).fetchall()

        lines: List[str] = []
        for raw in rows:
            rec = self._row_to_dict(raw)
            payload: Dict[str, Any] = {
                "prompt": rec["prompt"],
                "chosen": rec["preferred_response"],
                "rejected": rec["rejected_response"],
                "rating": rec["rating"],
            }
            if rec["h_state"] is not None:
                payload["h_state"] = rec["h_state"]
            if rec["detected_emotion"]:
                payload["detected_emotion"] = rec["detected_emotion"]
            if rec["corrected_emotion"]:
                payload["corrected_emotion"] = rec["corrected_emotion"]
            lines.append(json.dumps(payload, ensure_ascii=False) + "\n")
        self._atomic_write_jsonl(dest, lines)
        return len(lines)

    def export_affect_corrections_jsonl(self, output_path: str | Path) -> int:
        """Export rows with corrected emotions atomically for AffectiveANNModel retraining."""
        dest = Path(output_path)
        with self._db() as conn:
            rows = conn.execute(
                "SELECT * FROM feedback_records WHERE corrected_emotion IS NOT NULL AND corrected_emotion != '' ORDER BY id"
            ).fetchall()

        lines: List[str] = []
        for raw in rows:
            rec = self._row_to_dict(raw)
            payload = {
                "text": rec["prompt"],
                "detected_emotion": rec["detected_emotion"],
                "corrected_emotion": rec["corrected_emotion"],
                "h_state": rec["h_state"],
                "rating": rec["rating"],
            }
            lines.append(json.dumps(payload, ensure_ascii=False) + "\n")
        self._atomic_write_jsonl(dest, lines)
        return len(lines)
