"""3-Tier Cognitive Agent Memory Architecture (Working, Episodic & Semantic Memory).

Implements 2026 long-horizon agent memory best practices:
1. Working Memory: Bounded rolling conversation scratchpad with automatic compaction.
2. Episodic Memory: SQLite-persisted historical case decisions with temporal decay & vector recall.
3. Semantic Memory: Distilled durable enterprise facts/preferences extracted from episodes.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def _embed_text(text: str, dim: int = 128) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    for tok in text.lower().split():
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
        vec[h % dim] += 1.0
        for i in range(max(0, len(tok) - 2)):
            hs = int(hashlib.md5(tok[i : i + 3].encode("utf-8")).hexdigest(), 16)
            vec[hs % dim] += 0.5
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


class ThreeTierAgentMemory:
    """Combines short-term Working Memory with persistent Episodic and Semantic SQLite stores."""

    def __init__(self, db_path: Path, max_working_turns: int = 6):
        self.db_path = db_path
        self.max_working_turns = max_working_turns
        self.working_turns: List[Dict[str, str]] = []
        self.compacted_summary: str = ""
        self._init_db()

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS episodic_memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    event_text TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    importance REAL NOT NULL,
                    embedding_json TEXT NOT NULL,
                    created_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS semantic_memory (
                    fact_key TEXT PRIMARY KEY,
                    fact_value TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    updated_utc TEXT NOT NULL
                )
                """
            )
            conn.commit()

    # --- Tier 1: Working Memory + Compaction ---
    def add_turn(self, role: str, content: str) -> None:
        self.working_turns.append({"role": role, "content": content})
        if len(self.working_turns) > self.max_working_turns:
            overflow = self.working_turns[:-self.max_working_turns]
            self.working_turns = self.working_turns[-self.max_working_turns:]
            snippet = " | ".join(f"{t['role']}:{t['content'][:70]}" for t in overflow)
            self.compacted_summary = (self.compacted_summary + " ; " + snippet).strip(" ;")

    # --- Tier 2: Episodic Memory (Case History with Importance & Recency Decay) ---
    def record_episode(self, session_id: str, event_text: str, outcome: str, importance: float = 0.8) -> None:
        vec = _embed_text(f"{event_text} {outcome}")
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO episodic_memory
                (session_id, event_text, outcome, importance, embedding_json, created_utc)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    event_text,
                    outcome,
                    float(importance),
                    json.dumps(vec.tolist()),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.commit()

    def recall_episodes(self, query: str, top_k: int = 3, decay_lambda: float = 0.05) -> List[Dict[str, object]]:
        q_vec = _embed_text(query)
        now = datetime.now(timezone.utc)
        scored: List[Tuple[float, Dict[str, object]]] = []
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT id, session_id, event_text, outcome, importance, embedding_json, created_utc FROM episodic_memory"
            ).fetchall()
        for rid, sid, ev, out, imp, emb_str, ts_str in rows:
            c_vec = np.asarray(json.loads(emb_str), dtype=np.float32)
            sim = float(np.dot(q_vec, c_vec))
            ts = datetime.fromisoformat(ts_str)
            age_hours = max(0.0, (now - ts).total_seconds() / 3600.0)
            recency = math.exp(-decay_lambda * age_hours)
            # Generative Agents-style weighted score: relevance + recency + importance
            score = 0.60 * sim + 0.25 * float(imp) + 0.15 * recency
            scored.append((score, {
                "id": rid, "session_id": sid, "event_text": ev,
                "outcome": out, "similarity": round(sim, 4), "score": round(score, 4),
            }))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:top_k]]

    # --- Tier 3: Semantic Memory (Consolidated Durable Facts) ---
    def upsert_semantic_fact(self, fact_key: str, fact_value: str, confidence: float = 0.95) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO semantic_memory (fact_key, fact_value, confidence, updated_utc)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(fact_key) DO UPDATE SET
                    fact_value=excluded.fact_value,
                    confidence=excluded.confidence,
                    updated_utc=excluded.updated_utc
                """,
                (fact_key, fact_value, float(confidence), datetime.now(timezone.utc).isoformat()),
            )
            conn.commit()

    def get_all_semantic_facts(self) -> Dict[str, str]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute("SELECT fact_key, fact_value FROM semantic_memory ORDER BY fact_key").fetchall()
        return {k: v for k, v in rows}
