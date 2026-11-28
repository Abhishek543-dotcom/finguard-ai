"""Local Semantic Cache & Daily Token-Spend Circuit Breaker (Protects your $2 DeepSeek credit)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np

from finguard.config import ARTIFACTS_DIR, get_settings


def _hash_ngram_embed(text: str, dim: int = 128) -> np.ndarray:
    """Fast zero-download normalized character/word n-gram embedding fallback for tests & offline runs."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = text.lower().strip().split()
    for tok in tokens:
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
        vec[h % dim] += 1.0
        for i in range(len(tok) - 2):
            sub = tok[i : i + 3]
            hs = int(hashlib.md5(sub.encode("utf-8")).hexdigest(), 16)
            vec[hs % dim] += 0.5
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


class SemanticCacheAndBudgetBreaker:
    """SQLite-backed cosine-similarity cache paired with a hard daily USD circuit breaker."""

    def __init__(
        self,
        db_path: Optional[Path] = None,
        threshold: Optional[float] = None,
        daily_budget_cap_usd: Optional[float] = None,
        embed_fn: Optional[Callable[[str], np.ndarray]] = None,
    ):
        settings = get_settings()
        self.db_path = db_path or (ARTIFACTS_DIR / "semantic_cache.sqlite")
        self.threshold = threshold if threshold is not None else settings.semantic_cache_threshold
        self.daily_budget_cap_usd = (
            daily_budget_cap_usd if daily_budget_cap_usd is not None else settings.daily_budget_cap_usd
        )
        self.embed_fn = embed_fn or _hash_ngram_embed
        self._init_db()

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS semantic_cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_text TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS token_spend (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    day_utc TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    cost_usd REAL NOT NULL
                )
                """
            )
            conn.commit()

    def _embed(self, text: str) -> np.ndarray:
        vec = np.asarray(self.embed_fn(text), dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def lookup(self, query: str) -> Tuple[Optional[dict], float]:
        q_vec = self._embed(query)
        best_sim = -1.0
        best_payload = None
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute("SELECT embedding_json, response_json FROM semantic_cache").fetchall()
        for emb_str, resp_str in rows:
            c_vec = np.asarray(json.loads(emb_str), dtype=np.float32)
            if c_vec.shape != q_vec.shape:
                continue
            sim = float(np.dot(q_vec, c_vec))
            if sim > best_sim:
                best_sim = sim
                best_payload = json.loads(resp_str)
        if best_payload is not None and best_sim >= self.threshold:
            return best_payload, round(best_sim, 4)
        return None, round(max(best_sim, 0.0), 4)

    def store(self, query: str, response_payload: dict) -> None:
        q_vec = self._embed(query)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO semantic_cache (query_text, embedding_json, response_json, created_utc) VALUES (?, ?, ?, ?)",
                (
                    query,
                    json.dumps(q_vec.tolist()),
                    json.dumps(response_payload),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.commit()

    def record_spend(self, provider: str, input_tokens: int, output_tokens: int, cost_usd: float) -> None:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO token_spend (day_utc, provider, input_tokens, output_tokens, cost_usd) VALUES (?, ?, ?, ?, ?)",
                (today, provider, int(input_tokens), int(output_tokens), float(cost_usd)),
            )
            conn.commit()

    def daily_spend_usd(self) -> float:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with sqlite3.connect(self.db_path) as conn:
            val = conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0.0) FROM token_spend WHERE day_utc = ?", (today,)
            ).fetchone()[0]
        return round(float(val), 6)

    def is_circuit_open(self) -> bool:
        return self.daily_budget_cap_usd <= 0.0 or self.daily_spend_usd() >= self.daily_budget_cap_usd
