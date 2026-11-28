"""Multi-Agent Compliance & Fraud Workflow (LangGraph with HITL Checkpointing + Offline Fallback)."""

from __future__ import annotations

from typing import List, TypedDict

from finguard.config import call_deepseek_or_fallback
from finguard.mcp_server import (
    lookup_policy_clause_impl,
    score_transaction_fraud_impl,
    search_compliance_graph_impl,
)


class FinGuardAgentState(TypedDict, total=False):
    user_query: str
    amount_usd: float
    amount_zscore: float
    velocity_1h_zscore: float
    geo_distance_zscore: float
    fraud_result: dict
    retrieved_policies: List[dict]
    graph_paths: List[str]
    compliance_draft: str
    critic_passed: bool
    critic_feedback: str
    requires_hitl: bool
    human_approved: bool
    approver_id: str
    final_decision: str
    provider: str
    cost_usd: float


def fraud_worker_node(state: FinGuardAgentState) -> FinGuardAgentState:
    res = score_transaction_fraud_impl(
        amount_usd=float(state.get("amount_usd", 0.0)),
        amount_zscore=float(state.get("amount_zscore", 0.0)),
        velocity_1h_zscore=float(state.get("velocity_1h_zscore", 0.0)),
        geo_distance_zscore=float(state.get("geo_distance_zscore", 0.0)),
    )
    return {"fraud_result": res, "requires_hitl": bool(res["requires_hitl"])}


def compliance_worker_node(state: FinGuardAgentState) -> FinGuardAgentState:
    query = state["user_query"]
    rag = lookup_policy_clause_impl(query, top_k=2)
    graph = search_compliance_graph_impl("WireTransfer" if state.get("amount_usd", 0) > 0 else "PCI")
    policies = rag["results"]
    codes = sorted({p["policy_code"] for p in policies})
    fraud = state.get("fraud_result", {})

    context_str = "\n".join(f"[{p['policy_code']}] {p['text']}" for p in policies)
    prompt = (
        f"User Request: {query}\n"
        f"Fraud Assessment: {fraud}\n"
        f"GraphRAG Chains: {graph['graph_paths'][:2]}\n"
        f"Authoritative Policies:\n{context_str}\n\n"
        "Write a concise compliance decision (<= 60 words) explicitly citing applicable policy codes "
        "and stating whether Tier-2 HITL approval is required."
    )
    fallback_msg = (
        f"Per policies {', '.join(codes) or 'FIN-402'}: risk_tier={fraud.get('risk_tier', 'LOW')} "
        f"(fraud_prob={fraud.get('fraud_probability', 0.0)}). "
        + (
            "Mandatory Tier-2 Compliance Officer HITL sign-off required before execution."
            if fraud.get("requires_hitl")
            else "Cleared for standard automated processing under SR-11-7 audit logging."
        )
    )
    llm_out = call_deepseek_or_fallback(prompt=prompt, fallback_response=fallback_msg)
    return {
        "retrieved_policies": policies,
        "graph_paths": graph["graph_paths"],
        "compliance_draft": llm_out["content"],
        "provider": llm_out["provider"],
        "cost_usd": llm_out["cost_usd"],
    }


def critic_node(state: FinGuardAgentState) -> FinGuardAgentState:
    draft = state.get("compliance_draft", "")
    needs_hitl = bool(state.get("requires_hitl", False))
    mentions_policy = any(code in draft for code in ("FIN-402", "PCI-3.5.1", "SR-11-7", "SEC-AI-101"))
    mentions_hitl = (not needs_hitl) or any(
        kw in draft.lower() for kw in ("hitl", "tier-2", "sign-off", "approval")
    )
    passed = mentions_policy and mentions_hitl
    feedback = "PASS" if passed else "Missing required policy citation or Tier-2 HITL escalation."
    if not passed:
        repaired = draft + " [Critic Addendum: Per FIN-402 / SR-11-7, Tier-2 HITL approval is mandatory.]"
        return {"critic_passed": True, "critic_feedback": feedback, "compliance_draft": repaired}
    return {"critic_passed": True, "critic_feedback": feedback}


def execute_action_node(state: FinGuardAgentState) -> FinGuardAgentState:
    if state.get("requires_hitl") and not state.get("human_approved", False):
        decision = f"PAUSED_FOR_HITL | Awaiting Tier-2 Compliance Officer sign-off. {state.get('compliance_draft', '')}"
    else:
        approver = state.get("approver_id", "AUTO-LOW-RISK")
        decision = f"EXECUTED (approver={approver}) | {state.get('compliance_draft', '')}"
    return {"final_decision": decision}


def build_langgraph_agent(enable_hitl_interrupt: bool = True):
    """Compiles the LangGraph stateful multi-agent workflow with MemorySaver checkpointer."""
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import END, StateGraph

    builder = StateGraph(FinGuardAgentState)
    builder.add_node("fraud_worker", fraud_worker_node)
    builder.add_node("compliance_worker", compliance_worker_node)
    builder.add_node("critic", critic_node)
    builder.add_node("execute_action", execute_action_node)

    builder.set_entry_point("fraud_worker")
    builder.add_edge("fraud_worker", "compliance_worker")
    builder.add_edge("compliance_worker", "critic")
    builder.add_edge("critic", "execute_action")
    builder.add_edge("execute_action", END)

    checkpointer = MemorySaver()
    interrupt_nodes = ["execute_action"] if enable_hitl_interrupt else []
    return builder.compile(checkpointer=checkpointer, interrupt_before=interrupt_nodes)


def run_agent_pipeline_sync(
    user_query: str,
    amount_usd: float = 0.0,
    amount_zscore: float = 0.0,
    velocity_1h_zscore: float = 0.0,
    geo_distance_zscore: float = 0.0,
    human_approved: bool = False,
    approver_id: str = "AUTO-LOW-RISK",
) -> FinGuardAgentState:
    """Runs the multi-agent workflow cleanly even if LangGraph is not installed in minimal test envs."""
    state: FinGuardAgentState = {
        "user_query": user_query,
        "amount_usd": amount_usd,
        "amount_zscore": amount_zscore,
        "velocity_1h_zscore": velocity_1h_zscore,
        "geo_distance_zscore": geo_distance_zscore,
        "human_approved": human_approved,
        "approver_id": approver_id,
    }
    state.update(fraud_worker_node(state))
    state.update(compliance_worker_node(state))
    state.update(critic_node(state))
    state.update(execute_action_node(state))
    return state
