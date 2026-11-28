# FinGuard AI: Open-Source Enterprise Agentic AI, GenAI & MLOps Platform

An end-to-end, 100% open-source enterprise AI engineering showcase built to run locally on **macOS (Apple Silicon MPS / CPU)** using **MLflow**, **Poetry**, **PyTorch**, **Hugging Face (PEFT/LoRA, TRL/DPO)**, **Sentence-BERT**, **Qdrant**, **NetworkX GraphRAG**, **FastMCP (Model Context Protocol)**, **LangChain / LangGraph**, **Microsoft Presidio**, **FastAPI**, and **DeepSeek API** (protected by a local semantic cache and daily USD budget circuit breaker).

## Quick Start on macOS

### 1. Create Isolated Environment (Poetry — Recommended)
```bash
unzip finguard-ai.zip && cd finguard-ai
cp .env.example .env
# Edit .env and paste your DEEPSEEK_API_KEY (or leave blank to run in offline local/mock mode!)
make setup
```
*(Prefer standard `venv` instead of Poetry? Run `make setup-venv`.)*

### 2. Start Local MLflow Server (Terminal 1)
```bash
make mlflow
# Open http://127.0.0.1:5000 in your browser
```

### 3. Run Automated Unit & Regression Tests (Terminal 2)
```bash
make test
```

### 4. Launch JupyterLab & Run Notebooks 01 -> 10
```bash
make jupyter
```
Select the kernel **Python (FinGuard AI)** inside JupyterLab.

### 5. Launch Production Microservice or MCP Server
```bash
make api   # FastAPI gateway on http://127.0.0.1:8000/docs
make mcp   # Local Model Context Protocol (MCP) server
```

## 10-Notebook Mastery Curriculum

| # | Notebook | Key Topics & Enterprise Skills |
|---|---|---|
| 01 | `01_classical_ml_mlflow_baselines.ipynb` | DuckDB SQL features, Imbalanced Fraud ML (LogReg, IsolationForest, RF, LightGBM), PR-AUC, MLflow Registry `@champion` aliases |
| 02 | `02_small_llm_from_scratch_and_decoding.ipynb` | Mini-GPT Transformer Decoder from scratch in PyTorch (Causal Multi-Head Attention), MPS/CPU training, Temperature, Top-K, Top-P sampling & Entropy |
| 03 | `03_ir_bert_hybrid_rag_and_graphrag.ipynb` | Information Retrieval, Sentence-BERT Bi-Encoder, BM25, Qdrant, Reciprocal Rank Fusion (RRF), Cross-Encoder Reranking, NetworkX GraphRAG, Recall@k / MRR / NDCG@k |
| 04 | `04_peft_lora_quantization_distillation.ipynb` | LoRA math ($W_0 + \frac{\alpha}{r}BA$), Teacher-Student Distillation (DeepSeek -> Qwen2.5-0.5B), SFTTrainer, FP32 vs FP16 vs Dynamic INT8 Quantization |
| 05 | `05_dpo_preference_optimization_and_bandits.ipynb` | Direct Preference Optimization (DPO) & KL $\beta$ tuning, Contextual Multi-Armed Bandits (Thompson Sampling) for cost-aware Local-vs-API LLM routing |
| 06 | `06_mcp_server_client_tool_governance.ipynb` | Model Context Protocol (MCP) Server & Client, Tool Schemas, Resources, Capability Negotiation, Least-Privilege Tool Hygiene |
| 07 | `07_langgraph_multi_agent_hitl_and_tracing.ipynb` | LangChain & LangGraph Supervisor-Worker + Critic multi-agent orchestration, Checkpointing, Human-in-the-Loop (`interrupt_before`), Deterministic Replay, MLflow Tracing |
| 08 | `08_privacy_pci_redteaming_and_srm_governance.ipynb` | PCI-DSS 3.5.1 Luhn PAN masking & Presidio PII redaction, Prompt-Injection Firewall, 12-Case Red-Teaming Suite (ASR, Refusal Correctness), SR 11-7 Audit Trail |
| 09 | `09_llmops_eval_harness_judge_and_cicd.ipynb` | Golden Evaluation Harness, Calibrated LLM-as-a-Judge (DeepSeek + Cohen's Kappa human calibration), Prompt Version A/B Testing, CI/CD Regression Gates |
| 10 | `10_production_fastapi_caching_sre_and_showcase.ipynb` | Production FastAPI Gateway, Semantic Caching, Daily USD Budget Circuit Breaker, Canary Splitting & Instant Rollback, SLO/Error Budget Dashboard |
