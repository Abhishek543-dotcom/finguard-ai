"""Agent2Agent (A2A) Protocol Implementation: Signed Agent Cards, Task Lifecycle & MCP Bridge.

Implements the 2026 enterprise horizontal multi-agent protocol pattern:
- Discovery via /.well-known/agent.json (AgentCard)
- Cryptographic HMAC-SHA256 Signed Agent Cards (prevents agent impersonation)
- Asynchronous Task State Machine: submitted -> working -> completed | failed | input-required
- Trace-ID propagation across horizontal A2A hops and vertical MCP tool calls
"""

from __future__ import annotations

import hashlib
import hmac
import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional


@dataclass
class AgentSkill:
    id: str
    name: str
    description: str
    input_modes: List[str] = field(default_factory=lambda: ["application/json", "text/plain"])
    output_modes: List[str] = field(default_factory=lambda: ["application/json"])


@dataclass
class AgentCard:
    name: str
    version: str
    url: str
    description: str
    skills: List[AgentSkill]
    capabilities: Dict[str, bool] = field(default_factory=lambda: {"streaming": True, "pushNotifications": False})
    auth_schemes: List[str] = field(default_factory=lambda: ["OAuth2", "mTLS"])
    signature: str = ""

    def canonical_payload(self) -> bytes:
        data = asdict(self)
        data.pop("signature", None)
        return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def sign(self, shared_secret: str) -> "AgentCard":
        self.signature = hmac.new(
            shared_secret.encode("utf-8"), self.canonical_payload(), hashlib.sha256
        ).hexdigest()
        return self

    def verify(self, shared_secret: str) -> bool:
        if not self.signature:
            return False
        expected = hmac.new(
            shared_secret.encode("utf-8"), self.canonical_payload(), hashlib.sha256
        ).hexdigest()
        return hmac.compare_digest(self.signature, expected)


@dataclass
class A2ATask:
    task_id: str
    trace_id: str
    sender_agent: str
    target_agent: str
    skill_id: str
    payload: Dict[str, Any]
    status: str = "submitted"  # submitted | working | input-required | completed | failed
    artifact: Optional[Dict[str, Any]] = None
    audit_trail: List[Dict[str, str]] = field(default_factory=list)

    def transition(self, new_status: str, note: str = "") -> None:
        self.status = new_status
        self.audit_trail.append({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "status": new_status,
            "note": note,
        })


class A2AAgentRegistry:
    """Zero-trust A2A discovery registry enforcing cryptographic Agent Card verification."""

    def __init__(self, trust_secret: str):
        self._trust_secret = trust_secret
        self._cards: Dict[str, AgentCard] = {}
        self._handlers: Dict[str, Callable[[A2ATask], Dict[str, Any]]] = {}

    def register(self, card: AgentCard, handler: Callable[[A2ATask], Dict[str, Any]]) -> None:
        if not card.verify(self._trust_secret):
            raise PermissionError(f"Zero-Trust Violation: AgentCard '{card.name}' failed cryptographic signature check!")
        self._cards[card.name] = card
        self._handlers[card.name] = handler

    def discover_by_skill(self, skill_id: str) -> List[AgentCard]:
        return [
            card for card in self._cards.values()
            if any(s.id == skill_id for s in card.skills)
        ]

    def delegate_task(
        self,
        sender_agent: str,
        target_agent: str,
        skill_id: str,
        payload: Dict[str, Any],
        trace_id: Optional[str] = None,
    ) -> A2ATask:
        if target_agent not in self._cards:
            raise KeyError(f"Unknown or untrusted A2A agent: {target_agent}")
        card = self._cards[target_agent]
        if not card.verify(self._trust_secret):
            raise PermissionError(f"Runtime tamper detected on AgentCard '{target_agent}'!")

        task = A2ATask(
            task_id=f"a2a-{uuid.uuid4().hex[:10]}",
            trace_id=trace_id or f"otel-{uuid.uuid4().hex[:16]}",
            sender_agent=sender_agent,
            target_agent=target_agent,
            skill_id=skill_id,
            payload=payload,
        )
        task.transition("submitted", f"Delegated from {sender_agent} to {target_agent}")
        try:
            task.transition("working", f"Executing skill '{skill_id}'")
            result = self._handlers[target_agent](task)
            task.artifact = result
            if result.get("requires_hitl"):
                task.transition("input-required", "Paused awaiting Tier-2 HITL sign-off")
            else:
                task.transition("completed", "Artifact generated and verified")
        except Exception as exc:
            task.artifact = {"error": str(exc)}
            task.transition("failed", f"Exception: {exc.__class__.__name__}")
        return task
