# Chapter 03: Information Retrieval, Sentence-BERT, Hybrid RAG & GraphRAG

> **Companion Notebook:** `notebooks/03_ir_bert_hybrid_rag_and_graphrag.ipynb`  
> **Production Module:** `src/finguard/retrieval.py`  
> **Primary Stack:** Sentence-BERT (`all-MiniLM-L6-v2`), Cross-Encoder (`ms-marco-MiniLM-L-6-v2`), BM25, Qdrant, NetworkX

## 1. Executive Overview
Over 70% of RAG failures in enterprise production are **retrieval failures**, not LLM generation failures. Pure dense vector search excels at semantic paraphrasing (*"smurfing"* $\approx$ *"structuring"*) but frequently misses exact alphanumeric policy codes (`PCI-3.5.1`, `SR-11-7`, `FIN-402`). Conversely, pure BM25 nails exact identifiers but misses synonyms. **Hybrid Retrieval (BM25 + Dense + RRF) $\rightarrow$ Cross-Encoder Reranking $\rightarrow$ GraphRAG** solves both single-hop precision and multi-hop regulatory synthesis.

## 2. Mathematical Foundations

### 2.1 BM25 (Okapi Lexical Scoring)
$$\text{BM25}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{f(t, d) \cdot (k_1 + 1)}{f(t, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$
Where $k_1 \approx 1.5$ controls term-frequency saturation (so repeating a word 50 times doesn't dominate) and $b \approx 0.75$ normalizes for document length.

### 2.2 Bi-Encoder (Sentence-BERT) vs. Cross-Encoder
- **Bi-Encoder:** Computes $u = f_\theta(q)$ and $v = f_\theta(d)$ *independently* via mean-pooled BERT embeddings, enabling millisecond approximate nearest-neighbor (HNSW) cosine search: $\text{sim}(q, d) = \frac{u \cdot v}{\|u\|\|v\|}$.
- **Cross-Encoder:** Feeds `[CLS] query [SEP] doc [SEP]` through full joint self-attention across all layers, yielding far higher relevance accuracy at $O(|C|)$ inference cost—ideal for reranking the top 15–30 candidates down to top 3–5.

### 2.3 Reciprocal Rank Fusion (RRF)
Because BM25 scores (unbounded positive floats) and Cosine similarities ($[-1, 1]$) live on incompatible scales, RRF fuses rank positions cleanly without brittle score normalization:
$$\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}, \qquad k = 60$$

### 2.4 IR Ranking Metrics
- **Recall@k:** Did at least one ground-truth policy appear in the top $k$?
- **MRR:** $\frac{1}{|Q|}\sum_q \frac{1}{\text{rank}_q}$ (heavily rewards putting the exact answer at Rank #1).
- **NDCG@k:** $\frac{\text{DCG}@k}{\text{IDCG}@k}$, where $\text{DCG}@k = \sum_{i=1}^{k} \frac{2^{\text{rel}_i} - 1}{\log_2(i + 1)}$.

## 3. System Architecture
```text
User Query ──┬──► Sparse BM25 Index ───────┐
             │                             ├──► Reciprocal Rank Fusion (k=60) ──► Cross-Encoder Rerank ──► Top-3 Context
             ├──► Dense Sentence-BERT ─────┘
             └──► NetworkX Knowledge Graph ──► Multi-Hop Regulatory Paths (FIN-402 -> Tier-2 -> SR-11-7 Audit)
```

## 4. Production Failure Modes & Mitigations
| Failure Mode | Symptom | Fix |
| :--- | :--- | :--- |
| Blind fixed-char chunking | Policy header separated from bullet thresholds | Preserve document headers (`# Policy FIN-402`) inside every child chunk (implemented in `retrieval.py`) |
| Multi-hop blindspot | Query spans two policies (`FIN-402` + `SR-11-7`) | Traverse GraphRAG edges to pull linked regulatory entities |
| Stale index | Outdated compliance limits retrieved | Track document content hashes & versioned embeddings in Qdrant |

## 5. Staff / Principal Interview Q&A
- **Q: Why use RRF ($k=60$) instead of weighted sum $0.5 \cdot \text{BM25} + 0.5 \cdot \text{Cosine}$?**  
  *A:* BM25 score distributions vary wildly by query length and corpus size; min-max normalizing per query can artificially boost irrelevant noise. RRF is scale-invariant, parameter-robust, and consistently strong out of the box.
