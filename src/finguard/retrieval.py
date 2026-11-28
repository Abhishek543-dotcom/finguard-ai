"""Hybrid Information Retrieval (BM25 + Dense Embeddings + RRF) & NetworkX GraphRAG."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

from finguard.cache import _hash_ngram_embed
from finguard.config import POLICIES_DIR


@dataclass
class PolicyChunk:
    chunk_id: str
    policy_code: str
    source_file: str
    text: str


class SimpleBM25:
    """Dependency-free BM25 implementation (mirrors rank_bm25) for deterministic lexical retrieval."""

    def __init__(self, corpus_tokens: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.corpus_tokens = corpus_tokens
        self.k1 = k1
        self.b = b
        self.doc_len = [len(doc) for doc in corpus_tokens]
        self.avgdl = sum(self.doc_len) / max(len(self.doc_len), 1)
        self.N = len(corpus_tokens)
        self.df: Dict[str, int] = {}
        for doc in corpus_tokens:
            for tok in set(doc):
                self.df[tok] = self.df.get(tok, 0) + 1

    def get_scores(self, query_tokens: List[str]) -> np.ndarray:
        scores = np.zeros(self.N, dtype=np.float64)
        for i, doc in enumerate(self.corpus_tokens):
            tf_map: Dict[str, int] = {}
            for tok in doc:
                tf_map[tok] = tf_map.get(tok, 0) + 1
            dl = self.doc_len[i]
            score = 0.0
            for q in query_tokens:
                if q not in tf_map:
                    continue
                df = self.df.get(q, 0)
                idf = math.log(1 + (self.N - df + 0.5) / (df + 0.5))
                tf = tf_map[q]
                denom = tf + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1e-6))
                score += idf * (tf * (self.k1 + 1)) / denom
            scores[i] = score
        return scores


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


class HybridGraphRAGEngine:
    """Combines Sparse BM25 + Dense Vector Search via Reciprocal Rank Fusion + NetworkX Knowledge Graph."""

    def __init__(self, policies_dir: Optional[Path] = None, use_sentence_transformers: bool = False):
        self.policies_dir = policies_dir or POLICIES_DIR
        self.chunks: List[PolicyChunk] = self._load_policies()
        self.bm25 = SimpleBM25([_tokenize(c.text) for c in self.chunks])
        self._st_model = None
        if use_sentence_transformers:
            try:
                from sentence_transformers import SentenceTransformer
                self._st_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            except Exception:
                self._st_model = None
        self.dense_matrix = (
            np.vstack([self._encode(c.text) for c in self.chunks])
            if self.chunks
            else np.zeros((0, 128), dtype=np.float32)
        )
        self.graph = self._build_compliance_graph()

    def _encode(self, text: str) -> np.ndarray:
        if self._st_model is not None:
            return np.asarray(self._st_model.encode(text, normalize_embeddings=True), dtype=np.float32)
        return _hash_ngram_embed(text, dim=128)

    def _load_policies(self) -> List[PolicyChunk]:
        chunks: List[PolicyChunk] = []
        for path in sorted(self.policies_dir.glob("*.md")):
            raw = path.read_text(encoding="utf-8")
            code_match = re.search(r"\*\*Policy Code:\*\*\s*([A-Z0-9.-]+)", raw)
            policy_code = code_match.group(1) if code_match else path.stem.upper()
            lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
            header = lines[0] if lines else policy_code
            chunks.append(
                PolicyChunk(
                    chunk_id=f"{policy_code}-FULL",
                    policy_code=policy_code,
                    source_file=path.name,
                    text=raw.strip(),
                )
            )
            for idx, ln in enumerate(lines[1:], start=1):
                if ln.startswith("- **"):
                    chunks.append(
                        PolicyChunk(
                            chunk_id=f"{policy_code}-{idx}",
                            policy_code=policy_code,
                            source_file=path.name,
                            text=f"{header} | Policy {policy_code}: {ln}",
                        )
                    )
        return chunks

    def _build_compliance_graph(self) -> nx.DiGraph:
        G = nx.DiGraph()
        edges = [
            ("WireTransfer > 50k USD", "FIN-402", "GOVERNED_BY"),
            ("FraudProbability >= 0.70", "FIN-402", "GOVERNED_BY"),
            ("FIN-402", "Tier-2 Compliance Officer", "REQUIRES_HITL_FROM"),
            ("Tier-2 Compliance Officer", "SR-11-7 Audit Log", "MUST_LOG_IN"),
            ("PAN Credit Card", "PCI-3.5.1", "GOVERNED_BY"),
            ("PCI-3.5.1", "Local Masking Firewall", "ENFORCED_BY"),
            ("Production Model Promotion", "SR-11-7", "GOVERNED_BY"),
            ("SR-11-7", "CI/CD Regression Gate", "VALIDATED_BY"),
            ("MCP Tool Execution", "SEC-AI-101", "GOVERNED_BY"),
            ("SEC-AI-101", "Pydantic Schema & Secret Isolation", "ENFORCED_BY"),
        ]
        for src, dst, rel in edges:
            G.add_edge(src, dst, relation=rel)
        return G

    def search_hybrid(self, query: str, top_k: int = 3, rrf_k: int = 60) -> List[Tuple[PolicyChunk, float]]:
        if not self.chunks:
            return []
        bm25_scores = self.bm25.get_scores(_tokenize(query))
        sparse_order = np.argsort(bm25_scores)[::-1]
        sparse_ranks = {int(idx): rank + 1 for rank, idx in enumerate(sparse_order)}

        q_vec = self._encode(query)
        dense_scores = self.dense_matrix @ q_vec
        dense_order = np.argsort(dense_scores)[::-1]
        dense_ranks = {int(idx): rank + 1 for rank, idx in enumerate(dense_order)}

        fused = []
        for idx, chunk in enumerate(self.chunks):
            rrf = (1.0 / (rrf_k + sparse_ranks[idx])) + (1.0 / (rrf_k + dense_ranks[idx]))
            fused.append((chunk, round(float(rrf), 6)))
        fused.sort(key=lambda x: x[1], reverse=True)
        return fused[:top_k]

    def query_graph_paths(self, start_keyword: str) -> List[str]:
        matches = [n for n in self.graph.nodes if start_keyword.lower() in n.lower()]
        paths_out: List[str] = []
        for start in matches:
            for target in self.graph.nodes:
                if start == target:
                    continue
                for path in nx.all_simple_paths(self.graph, source=start, target=target, cutoff=4):
                    if len(path) >= 2:
                        triples = []
                        for u, v in zip(path[:-1], path[1:]):
                            rel = self.graph.edges[u, v].get("relation", "RELATED_TO")
                            triples.append(f"{u} --[{rel}]--> {v}")
                        paths_out.append(" | ".join(triples))
        return paths_out[:6]
