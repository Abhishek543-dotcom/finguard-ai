# FinGuard AI — Wikipedia-Style Engineering Encyclopedia (`docs/wiki/`)

Welcome to the deep-dive technical reference for **FinGuard AI**. Every Jupyter Notebook (`notebooks/01_*` through `notebooks/15_*`) has a dedicated, standalone Wikipedia-style article here covering **mathematical foundations, system architecture, hyperparameter trade-offs, production failure modes, SR 11-7 governance, and Staff/Principal AI interview questions**.

---

## Complete Table of Contents

| Chapter | Wiki Article | Companion Notebook | Production Modules |
| :--- | :--- | :--- | :--- |
| **01** | [Classical ML, SQL Features & MLflow Registry](01_classical_ml_mlflow_baselines.md) | `01_classical_ml_mlflow_baselines.ipynb` | `config.py` |
| **02** | [Small LLM (Mini-GPT) & Decoding Mechanics](02_small_llm_from_scratch_and_decoding.md) | `02_small_llm_from_scratch_and_decoding.ipynb` | `config.py` |
| **03** | [Information Retrieval, Sentence-BERT, Hybrid RAG & GraphRAG](03_ir_bert_hybrid_rag_and_graphrag.md) | `03_ir_bert_hybrid_rag_and_graphrag.ipynb` | `retrieval.py` |
| **04** | [PEFT / LoRA, Knowledge Distillation & Quantization](04_peft_lora_quantization_distillation.md) | `04_peft_lora_quantization_distillation.ipynb` | `config.py` |
| **05** | [Direct Preference Optimization (DPO) & Contextual Bandits](05_dpo_preference_optimization_and_bandits.md) | `05_dpo_preference_optimization_and_bandits.ipynb` | `config.py` |
| **06** | [Model Context Protocol (MCP) & Tool Governance](06_mcp_server_client_tool_governance.md) | `06_mcp_server_client_tool_governance.ipynb` | `mcp_server.py` |
| **07** | [LangGraph Multi-Agent Orchestration, HITL & MLflow Tracing](07_langgraph_multi_agent_hitl_and_tracing.md) | `07_langgraph_multi_agent_hitl_and_tracing.ipynb` | `agent.py` |
| **08** | [Privacy, PCI-DSS 3.5.1, Prompt-Injection & Red-Teaming](08_privacy_pci_redteaming_and_srm_governance.md) | `08_privacy_pci_redteaming_and_srm_governance.ipynb` | `guardrails.py` |
| **09** | [LLMOps Evaluation Harness, Calibrated Judge & CI/CD Gates](09_llmops_eval_harness_judge_and_cicd.md) | `09_llmops_eval_harness_judge_and_cicd.ipynb` | `config.py`, `retrieval.py` |
| **10** | [Production FastAPI Gateway, Semantic Caching & Agent SRE](10_production_fastapi_caching_sre_and_showcase.md) | `10_production_fastapi_caching_sre_and_showcase.ipynb` | `api.py`, `cache.py` |
| **11** | [GRPO Reasoning RL, Post-DPO (IPO/KTO/SimPO) & Test-Time Compute](11_grpo_reasoning_and_test_time_compute.md) | `11_grpo_reasoning_and_test_time_compute.ipynb` | `config.py` |
| **12** | [Agent2Agent (A2A) Protocol + MCP Enterprise Agent Mesh](12_a2a_protocol_mcp_interop_and_agent_mesh.md) | `12_a2a_protocol_mcp_interop_and_agent_mesh.ipynb` | `a2a.py`, `mcp_server.py` |
| **13** | [Context Engineering, Structured Outputs & Prefix KV-Caching](13_context_engineering_structured_outputs_and_caching.md) | `13_context_engineering_structured_outputs_and_caching.ipynb` | `context_engine.py` |
| **14** | [Agentic RAG (CRAG / Self-RAG) & 3-Tier Cognitive Memory](14_agentic_rag_crag_selfrag_and_longterm_memory.md) | `14_agentic_rag_crag_selfrag_and_longterm_memory.ipynb` | `memory.py`, `retrieval.py` |
| **15** | [DSPy Compilation, OpenTelemetry GenAI & Inference Physics](15_dspy_prompt_optimization_otel_and_inference_opt.md) | `15_dspy_prompt_optimization_otel_and_inference_opt.ipynb` | `config.py`, `retrieval.py` |

## Recommended Study Tracks
- **Foundations & ML Systems Track:** Chapters `01 -> 02 -> 03 -> 04 -> 05 -> 11`
- **Production Agentic Systems Track:** Chapters `06 -> 07 -> 12 -> 13 -> 14`
- **Enterprise Governance, Eval & SRE Track:** Chapters `08 -> 09 -> 10 -> 15`
