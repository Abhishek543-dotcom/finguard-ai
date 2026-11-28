# FinGuard AI — System Architecture, SR 11-7 Model Risk Management & SRE Runbook

## 1. Executive Architecture Overview
```text
Client / Analyst
   │
   ▼
[FastAPI Production Gateway (src/finguard/api.py)]
   ├── 1. Privacy & Security Firewall (Presidio + Luhn PCI PAN Masking + Prompt Injection Guard)
   ├── 2. Semantic Cache & Daily USD Budget Circuit Breaker (SQLite + Cosine Similarity)
   ├── 3. Contextual Bandit Router (Simple -> Local LoRA/DPO | Complex -> DeepSeek + LangGraph)
   ▼
[LangGraph Multi-Agent Orchestrator (src/finguard/agent.py)]
   ├── Fraud Worker ──────────► [FastMCP Server] ──► MLflow @champion LightGBM Model
   ├── Compliance Worker ─────► [Hybrid RAG + NetworkX GraphRAG] (BM25 + Qdrant + Cross-Encoder)
   ├── Critic / Verifier ─────► Citation & Policy Groundedness Check
   └── HITL Checkpoint Gate ──► Pauses on wires > $50,000 or High Fraud Risk
   │
   ▼
[MLflow Tracking, Tracing & Model Registry + Immutable SQLite Compliance Audit Log]
```

## 2. Model Risk Management (SR 11-7 Alignment)
1. **Conceptual Soundness:** Classical tabular fraud scoring uses interpretable tree ensembles (LightGBM); LLMs are restricted to language synthesis, policy grounding, and orchestration.
2. **Independent Challenger Benchmarking:** Every classical model, retrieval configuration, fine-tuned adapter, and prompt version is tracked in MLflow with explicit `@champion` vs `@challenger` aliases.
3. **Ongoing Monitoring & Outcomes Analysis:** Automated CI/CD regression gates (`tests/test_regression_gate.py`) block deployments if groundedness < 0.85, citation recall < 0.90, or red-team Attack Success Rate (ASR) > 0.05.
4. **Controls & Auditability:** Every request generates an immutable audit entry recording `trace_id`, SHA-256 input hash (zero raw PII stored), redacted entity counts, model/prompt version, and HITL approver ID.

## 3. Agent SRE Runbook & SLOs
| Metric | SLO Target | Alert Trigger | Mitigation / Runbook |
|---|---|---|---|
| End-to-End p95 Latency (Cached) | < 50 ms | > 100 ms | Inspect SQLite index & embedding model warm cache |
| End-to-End p95 Latency (Agent) | < 3,500 ms | > 5,000 ms | Check DeepSeek API latency; trip fallback to local LoRA |
| Daily Token Spend | < $0.25 / day | >= 80% cap | Circuit breaker opens automatically; route to local model |
| Safety / PCI Leak Incidents | 0 | >= 1 | Page on-call; halt canary via `POST /v1/canary/rollback` |
