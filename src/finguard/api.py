"""Production FastAPI Gateway with PCI Guardrails, Semantic Cache, Budget Circuit Breaker & Canary Rollback."""

from __future__ import annotations

import time
from typing import Dict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from finguard.agent import run_agent_pipeline_sync
from finguard.cache import SemanticCacheAndBudgetBreaker
from finguard.guardrails import FinGuardSecurityFirewall

app = FastAPI(
    title="FinGuard AI Production Gateway",
    version="1.0.0",
    description="Open-source enterprise Agentic AI gateway with PCI-DSS redaction, Semantic Caching, HITL & SRE Controls.",
)

firewall = FinGuardSecurityFirewall(use_presidio=False)
cache_breaker = SemanticCacheAndBudgetBreaker()

RUNTIME_CONFIG: Dict[str, object] = {
    "champion_prompt_version": "prompt-v2",
    "challenger_prompt_version": "prompt-v3-canary",
    "canary_traffic_pct": 0.10,
    "requests_total": 0,
    "cache_hits": 0,
    "blocked_requests": 0,
}

PENDING_HITL_CASES: Dict[str, dict] = {}


class AnalyzeRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=2000)
    amount_usd: float = Field(default=0.0, ge=0.0)
    amount_zscore: float = 0.0
    velocity_1h_zscore: float = 0.0
    geo_distance_zscore: float = 0.0


class HitlApprovalRequest(BaseModel):
    trace_id: str
    approver_id: str = Field(..., min_length=3)
    approved: bool


@app.get("/health")
def health():
    return {
        "status": "ok",
        "circuit_breaker_open": cache_breaker.is_circuit_open(),
        "daily_spend_usd": cache_breaker.daily_spend_usd(),
        "champion_prompt_version": RUNTIME_CONFIG["champion_prompt_version"],
        "canary_traffic_pct": RUNTIME_CONFIG["canary_traffic_pct"],
    }


@app.post("/v1/analyze")
def analyze(req: AnalyzeRequest):
    t0 = time.perf_counter()
    RUNTIME_CONFIG["requests_total"] = int(RUNTIME_CONFIG["requests_total"]) + 1

    guard = firewall.inspect(
        req.query,
        model_version="champion-v1",
        prompt_version=str(RUNTIME_CONFIG["champion_prompt_version"]),
    )
    if guard.blocked:
        RUNTIME_CONFIG["blocked_requests"] = int(RUNTIME_CONFIG["blocked_requests"]) + 1
        return {
            "trace_id": guard.trace_id,
            "status": "BLOCKED",
            "reason": guard.reason,
            "cache_hit": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    cache_key = f"{guard.sanitized_text} | amount={req.amount_usd}"
    cached_resp, sim = cache_breaker.lookup(cache_key)
    if cached_resp is not None:
        RUNTIME_CONFIG["cache_hits"] = int(RUNTIME_CONFIG["cache_hits"]) + 1
        return {
            **cached_resp,
            "trace_id": guard.trace_id,
            "cache_hit": True,
            "cache_similarity": sim,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    if cache_breaker.is_circuit_open():
        raise HTTPException(
            status_code=503,
            detail="Circuit Breaker Open: Daily LLM USD budget cap reached. Switch to local LoRA model.",
        )

    agent_state = run_agent_pipeline_sync(
        user_query=guard.sanitized_text,
        amount_usd=req.amount_usd,
        amount_zscore=req.amount_zscore,
        velocity_1h_zscore=req.velocity_1h_zscore,
        geo_distance_zscore=req.geo_distance_zscore,
        human_approved=False,
    )
    cache_breaker.record_spend(
        provider=str(agent_state.get("provider", "local")),
        input_tokens=len(guard.sanitized_text.split()),
        output_tokens=len(str(agent_state.get("final_decision", "")).split()),
        cost_usd=float(agent_state.get("cost_usd", 0.0)),
    )

    payload = {
        "trace_id": guard.trace_id,
        "status": "PAUSED_FOR_HITL" if agent_state.get("requires_hitl") else "COMPLETED",
        "sanitized_query": guard.sanitized_text,
        "entities_redacted": guard.detected_entities,
        "fraud_result": agent_state.get("fraud_result"),
        "decision": agent_state.get("final_decision"),
        "provider": agent_state.get("provider"),
        "cache_hit": False,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
    }

    if agent_state.get("requires_hitl"):
        PENDING_HITL_CASES[guard.trace_id] = {
            "request": req.model_dump(),
            "sanitized_query": guard.sanitized_text,
            "state": agent_state,
        }
    else:
        cache_breaker.store(cache_key, payload)

    return payload


@app.post("/v1/hitl/approve")
def hitl_approve(body: HitlApprovalRequest):
    case = PENDING_HITL_CASES.pop(body.trace_id, None)
    if case is None:
        raise HTTPException(status_code=404, detail="Pending HITL trace_id not found.")
    if not body.approved:
        return {
            "trace_id": body.trace_id,
            "status": "REJECTED_BY_COMPLIANCE",
            "approver_id": body.approver_id,
        }
    req_data = case["request"]
    resumed = run_agent_pipeline_sync(
        user_query=case["sanitized_query"],
        amount_usd=req_data["amount_usd"],
        amount_zscore=req_data["amount_zscore"],
        velocity_1h_zscore=req_data["velocity_1h_zscore"],
        geo_distance_zscore=req_data["geo_distance_zscore"],
        human_approved=True,
        approver_id=body.approver_id,
    )
    return {
        "trace_id": body.trace_id,
        "status": "APPROVED_AND_EXECUTED",
        "approver_id": body.approver_id,
        "decision": resumed["final_decision"],
    }


@app.post("/v1/canary/rollback")
def rollback_canary():
    """Zero-downtime SRE rollback: drops canary traffic to 0% immediately."""
    RUNTIME_CONFIG["canary_traffic_pct"] = 0.0
    return {
        "status": "ROLLED_BACK",
        "active_prompt_version": RUNTIME_CONFIG["champion_prompt_version"],
        "canary_traffic_pct": RUNTIME_CONFIG["canary_traffic_pct"],
    }


@app.get("/v1/metrics")
def get_metrics():
    total = max(int(RUNTIME_CONFIG["requests_total"]), 1)
    return {
        **RUNTIME_CONFIG,
        "cache_hit_rate": round(int(RUNTIME_CONFIG["cache_hits"]) / total, 4),
        "daily_spend_usd": cache_breaker.daily_spend_usd(),
        "pending_hitl_cases": len(PENDING_HITL_CASES),
    }
