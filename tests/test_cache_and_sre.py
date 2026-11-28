"""Tests for Semantic Cache hit/miss behavior and Daily Token Spend Circuit Breaker."""

import pathlib
from finguard.cache import SemanticCacheAndBudgetBreaker


def test_semantic_cache_hit_and_miss(tmp_path: pathlib.Path):
    cache = SemanticCacheAndBudgetBreaker(
        db_path=tmp_path / "cache.sqlite", threshold=0.85, daily_budget_cap_usd=0.25
    )
    query = "What are the Tier-2 compliance approval requirements under FIN-402?"
    hit, _ = cache.lookup(query)
    assert hit is None

    cache.store(query, {"answer": "FIN-402 requires Tier-2 HITL above 50,000 USD."})
    hit2, sim = cache.lookup("What are the Tier-2 compliance approval requirements under FIN-402")
    assert hit2 is not None
    assert sim >= 0.85
    assert "FIN-402" in hit2["answer"]


def test_budget_circuit_breaker_trips(tmp_path: pathlib.Path):
    cache = SemanticCacheAndBudgetBreaker(
        db_path=tmp_path / "budget.sqlite", daily_budget_cap_usd=0.10
    )
    assert cache.is_circuit_open() is False
    cache.record_spend("deepseek-api", 1000, 500, 0.06)
    assert cache.is_circuit_open() is False
    cache.record_spend("deepseek-api", 1000, 500, 0.05)
    assert cache.is_circuit_open() is True
    assert cache.daily_spend_usd() >= 0.10
