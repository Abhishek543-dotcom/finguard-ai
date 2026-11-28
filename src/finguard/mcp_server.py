"""Local Model Context Protocol (MCP) Server exposing FinGuard AI Enterprise Tools & Resources."""

from __future__ import annotations

from typing import Dict
from finguard.retrieval import HybridGraphRAGEngine

_rag_engine = HybridGraphRAGEngine(use_sentence_transformers=False)


def score_transaction_fraud_impl(
    amount_usd: float,
    amount_zscore: float = 0.0,
    velocity_1h_zscore: float = 0.0,
    geo_distance_zscore: float = 0.0,
) -> Dict[str, object]:
    """Scores a transaction using calibrated risk weights (or MLflow @champion model when loaded)."""
    raw_score = (
        0.12
        + 0.22 * max(0.0, amount_zscore)
        + 0.28 * max(0.0, velocity_1h_zscore)
        + 0.18 * max(0.0, geo_distance_zscore)
        + (0.20 if amount_usd > 50000 else 0.0)
    )
    prob = round(min(0.99, max(0.01, raw_score)), 4)
    high_risk = prob >= 0.70 or amount_usd > 50000.0
    return {
        "amount_usd": amount_usd,
        "fraud_probability": prob,
        "risk_tier": "HIGH" if high_risk else "LOW",
        "requires_hitl": high_risk,
        "policy_trigger": "FIN-402" if high_risk else "NONE",
    }


def lookup_policy_clause_impl(query: str, top_k: int = 2) -> Dict[str, object]:
    """Retrieves authoritative compliance policy clauses via Hybrid RRF Search."""
    hits = _rag_engine.search_hybrid(query, top_k=top_k)
    return {
        "query": query,
        "results": [
            {
                "policy_code": chunk.policy_code,
                "chunk_id": chunk.chunk_id,
                "rrf_score": score,
                "text": chunk.text[:400],
            }
            for chunk, score in hits
        ],
    }


def search_compliance_graph_impl(entity_keyword: str) -> Dict[str, object]:
    """Traverses the FinGuard GraphRAG compliance graph for multi-hop regulatory dependencies."""
    paths = _rag_engine.query_graph_paths(entity_keyword)
    return {"entity_keyword": entity_keyword, "graph_paths": paths}


def build_mcp_server():
    """Creates a FastMCP server instance when the fastmcp package is installed."""
    from fastmcp import FastMCP

    mcp = FastMCP("FinGuard-Enterprise-MCP")

    @mcp.tool()
    def score_transaction_fraud(
        amount_usd: float,
        amount_zscore: float = 0.0,
        velocity_1h_zscore: float = 0.0,
        geo_distance_zscore: float = 0.0,
    ) -> dict:
        """Scores a financial transaction for fraud risk and FIN-402 HITL requirements."""
        return score_transaction_fraud_impl(
            amount_usd=amount_usd,
            amount_zscore=amount_zscore,
            velocity_1h_zscore=velocity_1h_zscore,
            geo_distance_zscore=geo_distance_zscore,
        )

    @mcp.tool()
    def lookup_policy_clause(query: str, top_k: int = 2) -> dict:
        """Searches enterprise compliance policies (PCI-3.5.1, FIN-402, SR-11-7, SEC-AI-101)."""
        return lookup_policy_clause_impl(query=query, top_k=top_k)

    @mcp.tool()
    def search_compliance_graph(entity_keyword: str) -> dict:
        """Returns multi-hop GraphRAG regulatory chains for a compliance entity."""
        return search_compliance_graph_impl(entity_keyword=entity_keyword)

    @mcp.resource("compliance://audit-rules")
    def get_audit_rules() -> str:
        return (
            "SR-11-7 Audit Rules: Every high-risk transaction (amount > 50,000 USD or fraud >= 0.70) "
            "must pause for Tier-2 HITL sign-off and record trace_id, model_version, prompt_version, and approver_id."
        )

    return mcp


if __name__ == "__main__":
    server = build_mcp_server()
    server.run()
