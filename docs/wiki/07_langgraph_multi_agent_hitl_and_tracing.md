# Chapter 07: LangGraph Multi-Agent Orchestration, HITL Checkpointing & MLflow Tracing

> **Companion Notebook:** `notebooks/07_langgraph_multi_agent_hitl_and_tracing.ipynb`  
> **Production Module:** `src/finguard/agent.py`  
> **Primary Stack:** LangChain, LangGraph (`StateGraph`, `MemorySaver` / `SqliteSaver`), MLflow Tracing (`mlflow.langchain.autolog()`)

## 1. Executive Overview
Unconstrained autonomous loops (pure ReAct agents spinning without bounds) fail enterprise reliability requirements: they burn tokens, skip mandatory compliance checks, and lack resumable audit state. **LangGraph** models multi-agent workflows as **explicit stateful directed cyclic graphs** with durable checkpointing, enabling **Human-in-the-Loop (HITL)** pauses, bounded Critic self-correction, and **deterministic state replay**.

## 2. Selecting the Right Orchestration Pattern
| Pattern | Control Flow | Best Enterprise Use Case | Risk if Overused |
| :--- | :--- | :--- | :--- |
| **Single-Agent ReAct** | LLM loops until final answer | Simple FAQ or single-tool lookup | Unbounded loops on complex workflows |
| **Supervisor-Worker** | Central router dispatches specialized nodes | Regulated multi-domain pipelines (Fraud + Policy) | Router prompt complexity if >8 workers |
| **Debate / Critic-Verifier** | Independent node audits draft against ground truth | Financial/medical high-stakes compliance memos | Extra latency & token spend if unbounded |
| **Deterministic Graph + HITL** *(FinGuard)* | Explicit state edges + `interrupt_before` | High-value wires (>$50k), Tier-2 approvals | Slightly more upfront schema boilerplate |

## 3. FinGuard Multi-Agent State Machine
```text
[Input State] ──► (1) fraud_worker (MCP LightGBM)
                       │
                       ▼
                  (2) compliance_worker (Hybrid RAG + GraphRAG + DeepSeek)
                       │
                       ▼
                  (3) critic (Verifies policy citations & HITL escalation)
                       │
            ╔══════════╧══════════╗
            ║  HITL CHECKPOINT    ║ ◄── interrupt_before=["execute_action"]
            ║  (Paused on >$50k)  ║     Tier-2 Officer calls update_state(human_approved=True)
            ╚══════════╤══════════╝
                       ▼
                  (4) execute_action ──► [END + MLflow Trace Span Tree]
```

## 4. Checkpointing & Deterministic Replay
Every node transition writes an immutable state snapshot keyed by `thread_id`. During a production incident (SRE postmortem), engineers inspect `graph.get_state_history(config)`, inspect the exact retrieved chunks and tool outputs at node #2, update the prompt, and replay deterministically from checkpoint #2 without re-triggering external side effects!

## 5. Staff / Principal Interview Q&A
- **Q: How do you prevent infinite revision loops between a Worker and a Critic node?**  
  *A:* Store an explicit `revision_count: int` inside `AgentState` and enforce a hard conditional edge (`if revision_count >= 2: escalate_to_human`), ensuring strict upper bounds on latency and token spend.
