"""Tests for Hybrid BM25+Dense RRF Retrieval and NetworkX GraphRAG."""

from finguard.retrieval import HybridGraphRAGEngine


def test_hybrid_search_returns_correct_policy():
    engine = HybridGraphRAGEngine(use_sentence_transformers=False)
    hits_pci = engine.search_hybrid("PCI-3.5.1 Primary Account Number masking", top_k=2)
    assert len(hits_pci) == 2
    assert hits_pci[0][0].policy_code == "PCI-3.5.1"

    hits_wire = engine.search_hybrid("wire transfer exceeding 50,000 USD Tier-2 HITL", top_k=2)
    assert hits_wire[0][0].policy_code == "FIN-402"


def test_graphrag_multihop_traversal():
    engine = HybridGraphRAGEngine(use_sentence_transformers=False)
    paths = engine.query_graph_paths("WireTransfer")
    assert len(paths) > 0
    assert any("Tier-2 Compliance Officer" in p and "SR-11-7 Audit Log" in p for p in paths)
