"""Automated tests for 2026 GenAI Expansion: A2A Signed Cards, 3-Tier Memory & Context Engineering."""

import pathlib
import pytest
from pydantic import BaseModel, Field

from finguard.a2a import A2AAgentRegistry, AgentCard, AgentSkill
from finguard.context_engine import (
    ContextBudgetAssembler,
    ContextSection,
    parse_and_validate_structured_output,
)
from finguard.memory import ThreeTierAgentMemory


def test_a2a_signed_card_and_delegation():
    secret = "finguard-zero-trust-secret-2026"
    registry = A2AAgentRegistry(trust_secret=secret)

    card = AgentCard(
        name="ComplianceAuditAgent",
        version="2.0.0",
        url="http://127.0.0.1:8100/a2a",
        description="Audits wire transfers against FIN-402 and SR-11-7",
        skills=[AgentSkill(id="wire-audit", name="Wire Audit", description="Audit high-value wires")],
    ).sign(secret)

    registry.register(card, lambda task: {"decision": "HOLD", "requires_hitl": task.payload["amount_usd"] > 50000})

    found = registry.discover_by_skill("wire-audit")
    assert len(found) == 1 and found[0].name == "ComplianceAuditAgent"

    task = registry.delegate_task(
        sender_agent="TreasuryOrchestrator",
        target_agent="ComplianceAuditAgent",
        skill_id="wire-audit",
        payload={"amount_usd": 75000.0},
    )
    assert task.status == "input-required"
    assert task.artifact["requires_hitl"] is True
    assert len(task.audit_trail) == 3

    # Tampered/unsigned agent must be rejected
    rogue = AgentCard(
        name="RogueAgent", version="1.0", url="http://evil", description="bad", skills=[]
    ).sign("wrong-secret")
    with pytest.raises(PermissionError):
        registry.register(rogue, lambda t: {})


def test_three_tier_memory_compaction_and_recall(tmp_path: pathlib.Path):
    mem = ThreeTierAgentMemory(db_path=tmp_path / "memory.sqlite", max_working_turns=2)
    mem.add_turn("user", "Check wire #101 for Vendor Alpha")
    mem.add_turn("assistant", "Flagged under FIN-402")
    mem.add_turn("user", "Now check PCI-3.5.1 masking rules")
    assert len(mem.working_turns) == 2
    assert "Vendor Alpha" in mem.compacted_summary

    mem.record_episode("sess-1", "Blocked 80,000 USD structuring wire to Vendor Alpha", "ESCALATED_SAR", importance=0.95)
    mem.record_episode("sess-2", "Approved 120 USD office supplies invoice", "AUTO_APPROVED", importance=0.2)
    mem.upsert_semantic_fact("wire_hitl_threshold_usd", "50000")

    hits = mem.recall_episodes("Vendor Alpha wire structuring", top_k=1)
    assert len(hits) == 1
    assert "Vendor Alpha" in hits[0]["event_text"]
    assert mem.get_all_semantic_facts()["wire_hitl_threshold_usd"] == "50000"


def test_context_budget_assembler_and_structured_output():
    assembler = ContextBudgetAssembler(max_context_tokens=90)
    sections = [
        ContextSection("DYNAMIC_RAG", "Chunk " * 40, priority=2, cacheable_prefix=False),
        ContextSection("SYSTEM_RULES", "Cite FIN-402 and PCI-3.5.1 strictly.", priority=1, cacheable_prefix=True),
        ContextSection("LOW_PRIORITY_CHAT", "Chatter " * 60, priority=5, cacheable_prefix=False),
    ]
    packed = assembler.assemble(sections)
    # Cacheable prefix MUST appear first in prompt!
    assert packed["included_sections"][0] == "SYSTEM_RULES"
    assert "LOW_PRIORITY_CHAT" in packed["dropped_sections"]
    assert packed["prefix_cache_ratio"] > 0

    class WireDecision(BaseModel):
        policy_code: str
        requires_hitl: bool
        confidence: float = Field(..., ge=0.0, le=1.0)

    parsed = parse_and_validate_structured_output(
        'Here is the decision: {"policy_code": "FIN-402", "requires_hitl": true, "confidence": 0.96}',
        WireDecision,
    )
    assert parsed.policy_code == "FIN-402" and parsed.requires_hitl is True
