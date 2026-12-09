"""Component 2: Memory Engine.

Stores and retrieves:
1. User preferences (explicitly set or extracted from user messages)
2. Episodic conversation memories (with importance and affective salience)
3. Multi-turn conversation history per conversation_id
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Sequence


class MemoryEngine:
    """SQLite-backed Memory Engine for preferences, episodic memories, and dialogue history."""

    def __init__(self, db_path: str | Path = "data/memory_engine.sqlite3") -> None:
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._db() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS user_preferences (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_key TEXT NOT NULL,
                    pref_key TEXT NOT NULL,
                    pref_value TEXT NOT NULL,
                    category TEXT DEFAULT 'general',
                    confidence REAL DEFAULT 1.0,
                    created REAL NOT NULL,
                    updated REAL NOT NULL,
                    UNIQUE(user_key, pref_key)
                );
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_key TEXT NOT NULL,
                    content TEXT NOT NULL,
                    category TEXT DEFAULT 'fact',
                    importance REAL DEFAULT 0.5,
                    emotion TEXT DEFAULT 'CALM_EQUILIBRIUM',
                    valence REAL DEFAULT 0.0,
                    created REAL NOT NULL,
                    updated REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    user_key TEXT DEFAULT 'local_user',
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    emotion TEXT,
                    h_state_json TEXT,
                    created REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_prefs_user ON user_preferences(user_key);
                CREATE INDEX IF NOT EXISTS idx_mem_user ON memories(user_key, updated);
                CREATE INDEX IF NOT EXISTS idx_conv_id ON conversations(conversation_id, id);
                """
            )

    @contextmanager
    def _db(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(self.db_path)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # User Preferences
    # ------------------------------------------------------------------

    def set_preference(
        self,
        user_key: str,
        pref_key: str,
        pref_value: str,
        category: str = "general",
        confidence: float = 1.0,
    ) -> Dict[str, Any]:
        uk = str(user_key).strip() or "local_user"
        pk = str(pref_key).strip()
        pv = str(pref_value).strip()
        if not pk or not pv:
            raise ValueError("pref_key and pref_value must be non-empty")
        now = time.time()
        conf = max(0.0, min(1.0, float(confidence)))
        with self._db() as conn:
            conn.execute(
                """
                INSERT INTO user_preferences(user_key, pref_key, pref_value, category, confidence, created, updated)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_key, pref_key) DO UPDATE SET
                    pref_value = excluded.pref_value,
                    category = excluded.category,
                    confidence = excluded.confidence,
                    updated = excluded.updated
                """,
                (uk, pk, pv, str(category), conf, now, now),
            )
        return {
            "user_key": uk,
            "pref_key": pk,
            "pref_value": pv,
            "category": str(category),
            "confidence": conf,
            "updated": now,
        }

    def get_preferences(self, user_key: str) -> Dict[str, str]:
        uk = str(user_key).strip() or "local_user"
        with self._db() as conn:
            rows = conn.execute(
                "SELECT pref_key, pref_value FROM user_preferences WHERE user_key=? ORDER BY pref_key",
                (uk,),
            ).fetchall()
        return {str(k): str(v) for k, v in rows}

    def delete_preference(self, user_key: str, pref_key: str) -> bool:
        uk = str(user_key).strip() or "local_user"
        with self._db() as conn:
            cur = conn.execute(
                "DELETE FROM user_preferences WHERE user_key=? AND pref_key=?",
                (uk, str(pref_key).strip()),
            )
        return cur.rowcount > 0

    def extract_and_store_preferences(self, user_key: str, text: str) -> List[Dict[str, Any]]:
        """Detect explicit user preferences from natural language and store them."""
        raw = str(text or "").strip()
        if not raw:
            return []
        stored: List[Dict[str, Any]] = []
        lower = raw.lower()

        name_match = re.search(
            r"\b(?:my name is|call me)\s+([A-Za-z][A-Za-z0-9_-]{1,30})(?=\s+(?:and|but|please)\b|[.!?,;]|$)",
            raw,
            re.IGNORECASE,
        )
        if name_match:
            name_val = name_match.group(1).strip()
            if name_val.lower() not in {"not", "here", "sorry", "sure"}:
                stored.append(
                    self.set_preference(user_key, "user_name", name_val, category="identity", confidence=0.95)
                )

        if any(p in lower for p in ("be concise", "keep it short", "short answers", "brief answers", "prefer concise")):
            stored.append(
                self.set_preference(user_key, "response_style", "concise", category="style", confidence=0.9)
            )
        elif any(p in lower for p in ("be detailed", "explain in detail", "detailed answers", "be thorough", "prefer detailed")):
            stored.append(
                self.set_preference(user_key, "response_style", "detailed", category="style", confidence=0.9)
            )

        if any(p in lower for p in ("use simple language", "simple words", "plain english", "explain simply")):
            stored.append(
                self.set_preference(user_key, "language_level", "simple", category="style", confidence=0.9)
            )

        pref_match = re.search(r"\bi prefer\s+([^.!?\n]{3,80})", raw, re.IGNORECASE)
        if pref_match:
            pref_val = pref_match.group(1).strip()
            pref_lower = pref_val.lower()
            if any(k in pref_lower for k in ("concise", "short", "brief")):
                stored.append(
                    self.set_preference(user_key, "response_style", "concise", category="style", confidence=0.9)
                )
            elif any(k in pref_lower for k in ("detailed", "thorough", "in-depth")):
                stored.append(
                    self.set_preference(user_key, "response_style", "detailed", category="style", confidence=0.9)
                )
            elif "simple" in pref_lower:
                stored.append(
                    self.set_preference(user_key, "language_level", "simple", category="style", confidence=0.9)
                )
            else:
                stored.append(
                    self.set_preference(user_key, "user_preference", pref_val, category="general", confidence=0.85)
                )

        return stored

    # ------------------------------------------------------------------
    # Episodic Memory
    # ------------------------------------------------------------------

    def remember(
        self,
        user_key: str,
        content: str,
        category: str = "fact",
        importance: float = 0.6,
        emotion: str = "CALM_EQUILIBRIUM",
        valence: float = 0.0,
    ) -> int:
        text = str(content or "").strip()
        if not text:
            raise ValueError("Memory content cannot be empty")
        uk = str(user_key).strip() or "local_user"
        imp = max(0.0, min(1.0, float(importance)))
        val = max(-1.0, min(1.0, float(valence)))
        now = time.time()
        with self._db() as conn:
            cur = conn.execute(
                """
                INSERT INTO memories(user_key, content, category, importance, emotion, valence, created, updated)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (uk, text, str(category), imp, str(emotion), val, now, now),
            )
            return int(cur.lastrowid)

    def retrieve_memories(
        self,
        user_key: str,
        query: str,
        limit: int = 5,
        current_emotion: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        uk = str(user_key).strip() or "local_user"
        q_terms = set(re.findall(r"\w+", str(query or "").lower()))
        now = time.time()
        with self._db() as conn:
            rows = conn.execute(
                """
                SELECT id, content, category, importance, emotion, valence, created, updated
                FROM memories
                WHERE user_key=?
                ORDER BY updated DESC
                LIMIT 500
                """,
                (uk,),
            ).fetchall()

        scored: List[tuple] = []
        for mid, content, category, importance, emotion, valence, created, updated in rows:
            m_terms = set(re.findall(r"\w+", str(content).lower()))
            overlap_count = len(q_terms & m_terms) if q_terms else 0
            if overlap_count == 0 and float(importance) < 0.75:
                continue
            jaccard = overlap_count / max(1, len(q_terms | m_terms))
            recall = overlap_count / max(1, len(q_terms)) if q_terms else 0.0
            lexical = 0.55 * jaccard + 0.45 * recall
            age_days = max(0.0, (now - float(updated)) / 86400.0)
            recency_boost = 0.05 * math.exp(-age_days / 30.0)
            emo_boost = 0.08 if (current_emotion and emotion == current_emotion) else 0.0
            score = lexical + 0.20 * float(importance) + recency_boost + emo_boost
            scored.append(
                (
                    score,
                    {
                        "id": int(mid),
                        "content": str(content),
                        "category": str(category),
                        "importance": float(importance),
                        "emotion": str(emotion),
                        "valence": float(valence),
                        "score": round(float(score), 4),
                    },
                )
            )
        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored[: max(1, int(limit))]]

    def list_memories(self, user_key: str, limit: int = 50) -> List[Dict[str, Any]]:
        uk = str(user_key).strip() or "local_user"
        with self._db() as conn:
            rows = conn.execute(
                """
                SELECT id, content, category, importance, emotion, valence, created, updated
                FROM memories
                WHERE user_key=?
                ORDER BY id DESC
                LIMIT ?
                """,
                (uk, int(limit)),
            ).fetchall()
        return [
            {
                "id": int(r[0]),
                "content": r[1],
                "category": r[2],
                "importance": float(r[3]),
                "emotion": r[4],
                "valence": float(r[5]),
                "created": r[6],
                "updated": r[7],
            }
            for r in rows
        ]

    def delete_memory(self, memory_id: int, user_key: str) -> bool:
        uk = str(user_key).strip() or "local_user"
        with self._db() as conn:
            cur = conn.execute(
                "DELETE FROM memories WHERE id=? AND user_key=?",
                (int(memory_id), uk),
            )
        return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Conversation History
    # ------------------------------------------------------------------

    def add_turn(
        self,
        conversation_id: str,
        role: str,
        content: str,
        user_key: str = "local_user",
        emotion: Optional[str] = None,
        h_state: Optional[Sequence[float] | Dict[str, float]] = None,
    ) -> int:
        if role not in {"user", "assistant", "system"}:
            raise ValueError(f"Invalid role: {role!r}")
        h_json = json.dumps(h_state) if h_state is not None else None
        now = time.time()
        with self._db() as conn:
            cur = conn.execute(
                """
                INSERT INTO conversations(conversation_id, user_key, role, content, emotion, h_state_json, created)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(conversation_id),
                    str(user_key).strip() or "local_user",
                    role,
                    str(content),
                    str(emotion) if emotion is not None else None,
                    h_json,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def get_recent_turns(self, conversation_id: str, limit: int = 12) -> List[Dict[str, Any]]:
        with self._db() as conn:
            rows = conn.execute(
                """
                SELECT id, role, content, emotion, h_state_json, created
                FROM conversations
                WHERE conversation_id=?
                ORDER BY id DESC
                LIMIT ?
                """,
                (str(conversation_id), int(limit)),
            ).fetchall()
        out = []
        for r in reversed(rows):
            out.append(
                {
                    "id": int(r[0]),
                    "role": r[1],
                    "content": r[2],
                    "emotion": r[3],
                    "h_state": json.loads(r[4]) if r[4] else None,
                    "created": r[5],
                }
            )
        return out

    def search_conversations(
        self, conversation_id: str, query: str, limit: int = 5
    ) -> List[Dict[str, Any]]:
        q_terms = set(re.findall(r"\w+", str(query or "").lower()))
        if not q_terms:
            return []
        with self._db() as conn:
            rows = conn.execute(
                """
                SELECT id, role, content, emotion, created
                FROM conversations
                WHERE conversation_id=?
                ORDER BY id DESC
                LIMIT 500
                """,
                (str(conversation_id),),
            ).fetchall()
        scored = []
        for tid, role, content, emotion, created in rows:
            t_terms = set(re.findall(r"\w+", str(content).lower()))
            overlap = len(q_terms & t_terms)
            if overlap > 0:
                score = overlap / max(1, len(q_terms | t_terms))
                scored.append(
                    (
                        score,
                        {
                            "id": int(tid),
                            "role": role,
                            "content": content,
                            "emotion": emotion,
                            "created": created,
                            "score": round(float(score), 4),
                        },
                    )
                )
        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored[: max(1, int(limit))]]

    def clear_conversation(self, conversation_id: str) -> int:
        with self._db() as conn:
            cur = conn.execute(
                "DELETE FROM conversations WHERE conversation_id=?",
                (str(conversation_id),),
            )
        return int(cur.rowcount)

    # ------------------------------------------------------------------
    # Unified Context Builder & Telemetry
    # ------------------------------------------------------------------

    def build_memory_context(
        self,
        user_key: str,
        conversation_id: str,
        query: str,
        max_memories: int = 4,
        max_turns: int = 8,
        current_emotion: Optional[str] = None,
    ) -> Dict[str, Any]:
        prefs = self.get_preferences(user_key)
        memories = self.retrieve_memories(
            user_key, query, limit=max_memories, current_emotion=current_emotion
        )
        recent_turns = self.get_recent_turns(conversation_id, limit=max_turns)

        parts: List[str] = []
        if prefs:
            pref_lines = [f"- {k}: {v}" for k, v in prefs.items()]
            parts.append("User Preferences:\n" + "\n".join(pref_lines))
        if memories:
            mem_lines = [f"- [{m['category']}] {m['content']}" for m in memories]
            parts.append("Recalled Memories:\n" + "\n".join(mem_lines))

        return {
            "preferences": prefs,
            "memories": memories,
            "recent_turns": recent_turns,
            "context_summary": "\n\n".join(parts),
        }

    def get_stats(self, user_key: Optional[str] = None) -> Dict[str, int]:
        with self._db() as conn:
            if user_key:
                uk = str(user_key).strip() or "local_user"
                n_prefs = conn.execute(
                    "SELECT COUNT(*) FROM user_preferences WHERE user_key=?", (uk,)
                ).fetchone()[0]
                n_mem = conn.execute(
                    "SELECT COUNT(*) FROM memories WHERE user_key=?", (uk,)
                ).fetchone()[0]
                n_turns = conn.execute(
                    "SELECT COUNT(*) FROM conversations WHERE user_key=?", (uk,)
                ).fetchone()[0]
            else:
                n_prefs = conn.execute("SELECT COUNT(*) FROM user_preferences").fetchone()[0]
                n_mem = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
                n_turns = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
        return {
            "preferences_count": int(n_prefs),
            "memories_count": int(n_mem),
            "conversation_turns_count": int(n_turns),
        }
