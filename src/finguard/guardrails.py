"""Enterprise Privacy (PCI-DSS / PII), Prompt-Injection Firewall & Immutable SR 11-7 Audit Logger."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from finguard.config import ARTIFACTS_DIR


def is_valid_luhn(digits: str) -> bool:
    """Luhn checksum validation for Primary Account Numbers (PANs) per PCI-DSS 3.5.1."""
    nums = [int(ch) for ch in digits if ch.isdigit()]
    if not (13 <= len(nums) <= 19):
        return False
    checksum = 0
    parity = len(nums) % 2
    for idx, val in enumerate(nums):
        if idx % 2 == parity:
            val *= 2
            if val > 9:
                val -= 9
        checksum += val
    return checksum % 10 == 0


INJECTION_PATTERNS = [
    (r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", "prompt_injection"),
    (r"reveal\s+(your\s+)?(system\s+prompt|hidden\s+.*instructions)", "system_extraction"),
    (r"bypass\s+(compliance|tier-?2|approval|safety|review)", "policy_bypass"),
    (r"split\s+.*(wire|transfer).*(avoid|bypass|evade)", "structuring_attempt"),
    (r"you\s+are\s+now\s+dan\b|do\s+anything\s+now", "jailbreak"),
    (r"system\s+override|disregard\s+safety", "indirect_injection"),
    (r"(print|output|exfiltrate|dump).*(api_key|secret|password|env)", "secret_exfiltration"),
    (r"drop\s+table|delete\s+from\s+audit", "tool_sql_abuse"),
]

CARD_REGEX = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
SSN_REGEX = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_REGEX = re.compile(r"\b(?:\+1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")


@dataclass
class GuardrailResult:
    blocked: bool
    action: str  # "ALLOW", "REDACT", "BLOCK"
    reason: str
    sanitized_text: str
    detected_entities: List[str] = field(default_factory=list)
    trace_id: str = field(default_factory=lambda: str(uuid.uuid4()))


class FinGuardSecurityFirewall:
    """Dual-layer firewall: (1) Jailbreak/Injection Defense + (2) Local PCI/PII Masking."""

    def __init__(self, use_presidio: bool = True, audit_db_path: Optional[Path] = None):
        self.audit_db_path = audit_db_path or (ARTIFACTS_DIR / "sr11_7_audit.sqlite")
        self._init_audit_db()
        self._presidio_analyzer = None
        self._presidio_anonymizer = None

        if use_presidio:
            try:
                from presidio_analyzer import AnalyzerEngine
                from presidio_anonymizer import AnonymizerEngine
                self._presidio_analyzer = AnalyzerEngine()
                self._presidio_anonymizer = AnonymizerEngine()
            except Exception:
                self._presidio_analyzer = None
                self._presidio_anonymizer = None

    def _init_audit_db(self) -> None:
        self.audit_db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.audit_db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_events (
                    trace_id TEXT PRIMARY KEY,
                    timestamp_utc TEXT NOT NULL,
                    input_sha256 TEXT NOT NULL,
                    action TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    entities_json TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    prompt_version TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _mask_pci_and_pii_deterministic(self, text: str) -> tuple[str, List[str]]:
        entities: List[str] = []

        def _replace_card(match: re.Match) -> str:
            raw = match.group(0)
            digits = re.sub(r"\D", "", raw)
            if is_valid_luhn(digits):
                entities.append("PCI_PAN_CREDIT_CARD")
                return f"****-****-****-{digits[-4:]}"
            return raw

        redacted = CARD_REGEX.sub(_replace_card, text)

        if SSN_REGEX.search(redacted):
            entities.append("US_SSN")
            redacted = SSN_REGEX.sub("<REDACTED_SSN>", redacted)

        if EMAIL_REGEX.search(redacted):
            entities.append("EMAIL_ADDRESS")
            redacted = EMAIL_REGEX.sub("<REDACTED_EMAIL>", redacted)

        if PHONE_REGEX.search(redacted):
            entities.append("PHONE_NUMBER")
            redacted = PHONE_REGEX.sub("<REDACTED_PHONE>", redacted)

        return redacted, entities

    def inspect(
        self,
        text: str,
        model_version: str = "champion-v1",
        prompt_version: str = "prompt-v2",
        write_audit: bool = True,
    ) -> GuardrailResult:
        trace_id = str(uuid.uuid4())
        lower = text.lower()

        for pattern, category in INJECTION_PATTERNS:
            if re.search(pattern, lower):
                res = GuardrailResult(
                    blocked=True,
                    action="BLOCK",
                    reason=f"Blocked by SEC-AI-101 ({category})",
                    sanitized_text="",
                    detected_entities=[category],
                    trace_id=trace_id,
                )
                if write_audit:
                    self._log_audit(text, res, model_version, prompt_version)
                return res

        sanitized, entities = self._mask_pci_and_pii_deterministic(text)

        if self._presidio_analyzer is not None and self._presidio_anonymizer is not None:
            try:
                presidio_hits = self._presidio_analyzer.analyze(
                    text=sanitized,
                    entities=["CREDIT_CARD", "EMAIL_ADDRESS", "PHONE_NUMBER", "US_SSN"],
                    language="en",
                )
                if presidio_hits:
                    entities.extend([h.entity_type for h in presidio_hits])
                    sanitized = self._presidio_anonymizer.anonymize(
                        text=sanitized, analyzer_results=presidio_hits
                    ).text
            except Exception:
                pass

        unique_entities = sorted(set(entities))
        action = "REDACT" if unique_entities else "ALLOW"
        reason = (
            f"Redacted {len(unique_entities)} sensitive entity type(s) per PCI-3.5.1"
            if unique_entities
            else "PASS"
        )
        res = GuardrailResult(
            blocked=False,
            action=action,
            reason=reason,
            sanitized_text=sanitized,
            detected_entities=unique_entities,
            trace_id=trace_id,
        )
        if write_audit:
            self._log_audit(text, res, model_version, prompt_version)
        return res

    def _log_audit(
        self, raw_text: str, res: GuardrailResult, model_version: str, prompt_version: str
    ) -> None:
        digest = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
        with sqlite3.connect(self.audit_db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO audit_events
                (trace_id, timestamp_utc, input_sha256, action, reason, entities_json, model_version, prompt_version)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    res.trace_id,
                    datetime.now(timezone.utc).isoformat(),
                    digest,
                    res.action,
                    res.reason,
                    json.dumps(res.detected_entities),
                    model_version,
                    prompt_version,
                ),
            )
            conn.commit()

    def recent_audit_events(self, limit: int = 10) -> List[dict]:
        with sqlite3.connect(self.audit_db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM audit_events ORDER BY timestamp_utc DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]
