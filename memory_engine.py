"""Component 2: Memory Engine.

Stores and retrieves:
1. User preferences (explicitly set or extracted from user messages)
2. Episodic conversation memories (with importance and affective salience)
3. Multi-turn conversation history per conversation_id
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional, Sequence, Set, Tuple

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
        "has", "have", "he", "her", "his", "i", "in", "is", "it", "its", "me",
        "my", "of", "on", "or", "our", "she", "so", "that", "the", "their",
        "them", "there", "they", "this", "to", "us", "was", "we", "were",
        "what", "when", "where", "which", "who", "why", "will", "with", "you",
        "your", "do", "does", "did", "can", "could", "should", "would", "how",
    }
)


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(dot / (na * nb))


def _derive_embedder_space(embedder: Optional[Callable[[str], Sequence[float]]]) -> Optional[str]:
    """Derive a restart-stable identifier for an embedding space (changes when model weights change)."""
    if embedder is None:
        return None
    owner = getattr(embedder, "__self__", None)
    qual = getattr(embedder, "__qualname__", type(embedder).__qualname__)
    mod = getattr(embedder, "__module__", type(embedder).__module__)
    base_name = f"{mod}.{qual}"
    if owner is not None and hasattr(owner, "state_dict"):
        try:
            sd = owner.state_dict()
            h = hashlib.sha256(base_name.encode("utf-8"))
            for key in sorted(sd.keys()):
                tensor = sd[key]
                h.update(key.encode("utf-8"))
                h.update(str(tuple(tensor.shape)).encode("utf-8"))
                # Deterministic lightweight digest of tensor values across restarts
                flat = tensor.detach().cpu().float().reshape(-1)
                if flat.numel() > 0:
                    sample = flat[:16] if flat.numel() <= 32 else flat[:: max(1, flat.numel() // 16)][:16]
                    h.update(f"{float(flat.sum().item()):.6f}:{float(sample.norm().item()):.6f}".encode("utf-8"))
            return f"{base_name}:{h.hexdigest()[:16]}"
        except Exception:
            pass
    return base_name


class MemoryEngine:
    """SQLite-backed Memory Engine for preferences, episodic memories, dialogue history, and session affect."""

    def __init__(
        self,
        db_path: str | Path = "data/memory_engine.sqlite3",
        embedder: Optional[Callable[[str], Sequence[float]]] = None,
        embedder_id: Optional[str] = None,
    ) -> None:
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        self._memory_conn: Optional[sqlite3.Connection] = None
        space = str(embedder_id).strip() if embedder_id else _derive_embedder_space(embedder)
        self._encoder_state: Tuple[Optional[Callable[[str], Sequence[float]]], Optional[str]] = (
            embedder,
            space,
        )
        self._failed_backfill_ids: Set[int] = set()
        if self.db_path != ":memory:":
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
                    embedding_json TEXT,
                    embedding_space TEXT,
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
                CREATE TABLE IF NOT EXISTS session_affect_state (
                    user_key TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    h_state_json TEXT NOT NULL,
                    h_prev_json TEXT,
                    last_emotion TEXT DEFAULT 'CALM_EQUILIBRIUM',
                    step_count INTEGER DEFAULT 0,
                    updated REAL NOT NULL,
                    PRIMARY KEY (user_key, conversation_id)
                );
                CREATE INDEX IF NOT EXISTS idx_prefs_user ON user_preferences(user_key);
                CREATE INDEX IF NOT EXISTS idx_mem_user ON memories(user_key, updated);
                CREATE INDEX IF NOT EXISTS idx_conv_id ON conversations(conversation_id, id);
                CREATE INDEX IF NOT EXISTS idx_conv_user_id ON conversations(user_key, conversation_id, id);
                """
            )
            # Safely migrate existing SQLite DBs missing newer columns (idempotent across concurrent workers)
            def _ensure_column(table: str, col_name: str, col_def: str) -> None:
                existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
                if col_name not in existing:
                    try:
                        conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}")
                    except sqlite3.OperationalError as exc:
                        if "duplicate column name" not in str(exc).lower():
                            raise

            _ensure_column("memories", "embedding_json", "TEXT")
            _ensure_column("memories", "embedding_space", "TEXT")
            _ensure_column("session_affect_state", "h_prev_json", "TEXT")

    @property
    def embedder(self) -> Optional[Callable[[str], Sequence[float]]]:
        return self._encoder_state[0]

    @property
    def embedder_space(self) -> Optional[str]:
        return self._encoder_state[1]

    def set_embedder(
        self,
        embedder: Optional[Callable[[str], Sequence[float]]],
        embedder_id: Optional[str] = None,
    ) -> None:
        space = str(embedder_id).strip() if embedder_id else _derive_embedder_space(embedder)
        with self._lock:
            self._encoder_state = (embedder, space)
            self._failed_backfill_ids.clear()

    @staticmethod
    def _extract_terms(text: str) -> set:
        raw = set(re.findall(r"\w+", str(text or "").lower()))
        return {t for t in raw if t not in _STOPWORDS}

    @staticmethod
    def _run_embedder(
        embedder: Optional[Callable[[str], Sequence[float]]], text: str
    ) -> Optional[List[float]]:
        if embedder is None:
            return None
        try:
            vec = embedder(text)
            if vec is not None and len(vec) > 0:
                return [float(v) for v in vec]
        except Exception:
            pass
        return None

    def _compute_embedding(self, text: str) -> Optional[List[float]]:
        embedder, _ = self._encoder_state
        return self._run_embedder(embedder, text)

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
        embedding: Optional[Sequence[float]] = None,
        embedding_space: Optional[str] = None,
    ) -> int:
        text = str(content or "").strip()
        if not text:
            raise ValueError("Memory content cannot be empty")
        uk = str(user_key).strip() or "local_user"
        imp = max(0.0, min(1.0, float(importance)))
        val = max(-1.0, min(1.0, float(valence)))
        # Capture encoder callback and space atomically once for this operation
        embedder, cur_space = self._encoder_state
        explicit_space = str(embedding_space).strip() if embedding_space else None
        if embedding is not None and len(embedding) > 0 and explicit_space:
            emb_vec: Optional[List[float]] = [float(v) for v in embedding]
            emb_space: Optional[str] = explicit_space
        elif embedder is not None:
            # Never assume an untyped caller vector matches the active encoder's space
            emb_vec = self._run_embedder(embedder, text)
            emb_space = cur_space if emb_vec is not None else None
        elif embedding is not None and len(embedding) > 0:
            emb_vec = [float(v) for v in embedding]
            emb_space = "explicit_untyped"
        else:
            emb_vec = None
            emb_space = None
        emb_json = json.dumps(emb_vec) if emb_vec is not None else None
        now = time.time()
        with self._db() as conn:
            cur = conn.execute(
                """
                INSERT INTO memories(user_key, content, category, importance, emotion, valence, embedding_json, embedding_space, created, updated)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (uk, text, str(category), imp, str(emotion), val, emb_json, emb_space, now, now),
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
        q_terms = self._extract_terms(query)
        # Capture one immutable encoder snapshot for query, comparison, and backfill
        embedder, cur_space = self._encoder_state
        q_emb = self._run_embedder(embedder, query)
        now = time.time()
        sql_parts = [
            """
            SELECT id, content, category, importance, emotion, valence, embedding_json, embedding_space, created, updated
            FROM (
                SELECT id, content, category, importance, emotion, valence, embedding_json, embedding_space, created, updated
                FROM memories
                WHERE user_key=?
                ORDER BY updated DESC
                LIMIT 500
            )
            """,
            """
            SELECT id, content, category, importance, emotion, valence, embedding_json, embedding_space, created, updated
            FROM memories
            WHERE user_key=? AND importance >= 0.85
            """,
        ]
        sql_params: List[Any] = [uk, uk]
        if q_terms:
            top_terms = sorted(q_terms, key=len, reverse=True)[:8]
            like_clauses = []
            for term in top_terms:
                escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                like_clauses.append("LOWER(content) LIKE ? ESCAPE '\\'")
                sql_params.append(f"%{escaped}%")
            sql_parts.append(
                f"""
                SELECT id, content, category, importance, emotion, valence, embedding_json, embedding_space, created, updated
                FROM (
                    SELECT id, content, category, importance, emotion, valence, embedding_json, embedding_space, created, updated
                    FROM memories
                    WHERE user_key=? AND ({" OR ".join(like_clauses)})
                    ORDER BY updated DESC
                    LIMIT 200
                )
                """
            )
            # Insert user_key param right before the LIKE params for this branch
            sql_params.insert(len(sql_params) - len(top_terms), uk)

        with self._db() as conn:
            rows = conn.execute("\nUNION\n".join(sql_parts), tuple(sql_params)).fetchall()

        with self._lock:
            failed_snapshot = set(self._failed_backfill_ids)

        scored: List[tuple] = []
        backfill_updates: List[tuple] = []
        newly_failed: Set[int] = set()
        backfill_attempts = 0
        max_backfill_per_query = 32
        for mid, content, category, importance, emotion, valence, emb_json, emb_space, created, updated in rows:
            m_terms = self._extract_terms(content)
            overlap_count = len(q_terms & m_terms) if q_terms else 0

            semantic_sim = 0.0
            if q_emb is not None:
                m_emb: Optional[List[float]] = None
                has_matching_space = (emb_space == cur_space)
                if emb_json and has_matching_space:
                    try:
                        parsed_emb = json.loads(emb_json)
                        if isinstance(parsed_emb, list) and len(parsed_emb) > 0:
                            m_emb = [float(v) for v in parsed_emb]
                    except (ValueError, TypeError):
                        m_emb = None
                if (
                    m_emb is None
                    and int(mid) not in failed_snapshot
                    and backfill_attempts < max_backfill_per_query
                ):
                    backfill_attempts += 1
                    m_emb = self._run_embedder(embedder, content)
                    if m_emb is not None:
                        backfill_updates.append((json.dumps(m_emb), cur_space, int(mid)))
                    else:
                        # Defer retries on rows that fail embedding so later rows are not starved
                        newly_failed.add(int(mid))
                if m_emb is not None:
                    semantic_sim = max(0.0, _cosine_similarity(q_emb, m_emb))

            # Filter out unrelated low/medium-importance memories; keep high-importance core facts (>=0.85)
            # or memories matching lexically or semantically.
            if overlap_count == 0 and semantic_sim < 0.35 and float(importance) < 0.85:
                continue

            jaccard = overlap_count / max(1, len(q_terms | m_terms))
            recall = overlap_count / max(1, len(q_terms)) if q_terms else 0.0
            lexical = 0.55 * jaccard + 0.45 * recall
            relevance = (0.55 * lexical + 0.45 * semantic_sim) if q_emb is not None else lexical
            age_days = max(0.0, (now - float(updated)) / 86400.0)
            recency_boost = 0.05 * math.exp(-age_days / 30.0)
            emo_boost = 0.08 if (current_emotion and emotion == current_emotion) else 0.0
            score = relevance + 0.20 * float(importance) + recency_boost + emo_boost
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
                        "semantic_similarity": round(float(semantic_sim), 4),
                        "score": round(float(score), 4),
                    },
                )
            )
        if newly_failed:
            with self._lock:
                self._failed_backfill_ids.update(newly_failed)
        if backfill_updates:
            try:
                with self._db() as conn:
                    conn.executemany(
                        "UPDATE memories SET embedding_json=?, embedding_space=? WHERE id=?",
                        backfill_updates,
                    )
            except sqlite3.Error:
                pass
        scored.sort(key=lambda item: item[0], reverse=True)
        safe_limit = max(1, min(500, int(limit)))
        return [item[1] for item in scored[:safe_limit]]

    def list_memories(self, user_key: str, limit: int = 50) -> List[Dict[str, Any]]:
        uk = str(user_key).strip() or "local_user"
        safe_limit = max(1, min(500, int(limit)))
        with self._db() as conn:
            rows = conn.execute(
                """
                SELECT id, content, category, importance, emotion, valence, created, updated
                FROM memories
                WHERE user_key=?
                ORDER BY id DESC
                LIMIT ?
                """,
                (uk, safe_limit),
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
        cid = str(conversation_id).strip() or "default"
        uk = str(user_key).strip() or "local_user"
        h_json = json.dumps(h_state) if h_state is not None else None
        now = time.time()
        with self._db() as conn:
            cur = conn.execute(
                """
                INSERT INTO conversations(conversation_id, user_key, role, content, emotion, h_state_json, created)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cid,
                    uk,
                    role,
                    str(content),
                    str(emotion) if emotion is not None else None,
                    h_json,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def get_recent_turns(
        self,
        conversation_id: str,
        limit: int = 12,
        user_key: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        cid = str(conversation_id).strip() or "default"
        safe_limit = max(1, min(500, int(limit)))
        with self._db() as conn:
            if user_key is not None:
                uk = str(user_key).strip() or "local_user"
                rows = conn.execute(
                    """
                    SELECT id, role, content, emotion, h_state_json, created
                    FROM conversations
                    WHERE conversation_id=? AND user_key=?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (cid, uk, safe_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, role, content, emotion, h_state_json, created
                    FROM conversations
                    WHERE conversation_id=?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (cid, safe_limit),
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
        self,
        conversation_id: str,
        query: str,
        limit: int = 5,
        user_key: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        cid = str(conversation_id).strip() or "default"
        q_terms = set(re.findall(r"\w+", str(query or "").lower()))
        if not q_terms:
            return []
        with self._db() as conn:
            if user_key is not None:
                uk = str(user_key).strip() or "local_user"
                rows = conn.execute(
                    """
                    SELECT id, role, content, emotion, created
                    FROM conversations
                    WHERE conversation_id=? AND user_key=?
                    ORDER BY id DESC
                    LIMIT 500
                    """,
                    (cid, uk),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, role, content, emotion, created
                    FROM conversations
                    WHERE conversation_id=?
                    ORDER BY id DESC
                    LIMIT 500
                    """,
                    (cid,),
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
        safe_limit = max(1, min(500, int(limit)))
        return [item[1] for item in scored[:safe_limit]]

    def clear_conversation(
        self, conversation_id: str, user_key: Optional[str] = None
    ) -> int:
        cid = str(conversation_id).strip() or "default"
        with self._db() as conn:
            if user_key is not None:
                uk = str(user_key).strip() or "local_user"
                cur = conn.execute(
                    "DELETE FROM conversations WHERE conversation_id=? AND user_key=?",
                    (cid, uk),
                )
                conn.execute(
                    "DELETE FROM session_affect_state WHERE conversation_id=? AND user_key=?",
                    (cid, uk),
                )
            else:
                cur = conn.execute(
                    "DELETE FROM conversations WHERE conversation_id=?",
                    (cid,),
                )
                conn.execute(
                    "DELETE FROM session_affect_state WHERE conversation_id=?",
                    (cid,),
                )
        return int(cur.rowcount)

    # ------------------------------------------------------------------
    # Per-Session Affective State Isolation
    # ------------------------------------------------------------------

    def get_session_affect(
        self, user_key: str, conversation_id: str
    ) -> Optional[Dict[str, Any]]:
        uk = str(user_key).strip() or "local_user"
        cid = str(conversation_id).strip() or "default"
        with self._db() as conn:
            row = conn.execute(
                """
                SELECT h_state_json, h_prev_json, last_emotion, step_count, updated
                FROM session_affect_state
                WHERE user_key=? AND conversation_id=?
                """,
                (uk, cid),
            ).fetchone()
        if not row:
            return None
        try:
            h_list = json.loads(row[0])
            if not isinstance(h_list, list) or len(h_list) != 8:
                return None
            h_state_vals = [float(v) for v in h_list]
        except (ValueError, TypeError):
            return None
        h_prev_list: Optional[List[float]] = None
        if row[1]:
            try:
                parsed_prev = json.loads(row[1])
                if isinstance(parsed_prev, list) and len(parsed_prev) == 8:
                    h_prev_list = [float(v) for v in parsed_prev]
            except (ValueError, TypeError):
                h_prev_list = None
        return {
            "h_state": h_state_vals,
            "h_prev": h_prev_list,
            "last_emotion": str(row[2] or "CALM_EQUILIBRIUM"),
            "step_count": int(row[3] or 0),
            "updated": float(row[4]),
        }

    def save_session_affect(
        self,
        user_key: str,
        conversation_id: str,
        h_state: Sequence[float],
        last_emotion: str = "CALM_EQUILIBRIUM",
        step_count: int = 0,
        h_prev: Optional[Sequence[float]] = None,
    ) -> None:
        uk = str(user_key).strip() or "local_user"
        cid = str(conversation_id).strip() or "default"
        vec = [float(v) for v in h_state]
        if len(vec) != 8:
            raise ValueError("h_state must have length 8")
        prev_json: Optional[str] = None
        if h_prev is not None:
            prev_vec = [float(v) for v in h_prev]
            if len(prev_vec) != 8:
                raise ValueError("h_prev must have length 8")
            prev_json = json.dumps(prev_vec)
        now = time.time()
        with self._db() as conn:
            conn.execute(
                """
                INSERT INTO session_affect_state(user_key, conversation_id, h_state_json, h_prev_json, last_emotion, step_count, updated)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_key, conversation_id) DO UPDATE SET
                    h_state_json = excluded.h_state_json,
                    h_prev_json = excluded.h_prev_json,
                    last_emotion = excluded.last_emotion,
                    step_count = excluded.step_count,
                    updated = excluded.updated
                """,
                (uk, cid, json.dumps(vec), prev_json, str(last_emotion), int(step_count), now),
            )

    def reset_session_affect(self, user_key: str, conversation_id: str) -> bool:
        uk = str(user_key).strip() or "local_user"
        cid = str(conversation_id).strip() or "default"
        with self._db() as conn:
            cur = conn.execute(
                "DELETE FROM session_affect_state WHERE user_key=? AND conversation_id=?",
                (uk, cid),
            )
        return cur.rowcount > 0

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
        recent_turns = self.get_recent_turns(
            conversation_id, limit=max_turns, user_key=user_key
        )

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
