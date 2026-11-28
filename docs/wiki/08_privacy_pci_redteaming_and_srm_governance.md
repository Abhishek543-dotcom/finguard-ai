# Chapter 08: Privacy, PCI-DSS 3.5.1 Masking, Prompt-Injection Defense & Red-Teaming

> **Companion Notebook:** `notebooks/08_privacy_pci_redteaming_and_srm_governance.ipynb`  
> **Production Module:** `src/finguard/guardrails.py`  
> **Primary Stack:** Luhn PAN Validator, Microsoft Presidio, Regex + Classifier Injection Firewall, Immutable SQLite Audit Log

## 1. Executive Overview
In Tier-1 financial institutions, a single unmasked Primary Account Number (PAN) sent to an external LLM endpoint constitutes a reportable **PCI-DSS 3.5.1** violation. Similarly, **indirect prompt injections** embedded inside vendor invoices or RAG documents can hijack tool calls. FinGuard implements **defense-in-depth** locally on-device before any external API call is permitted.

## 2. Security Control Architecture
```text
Raw User / Document Input
   │
   ▼
[Layer 1: Prompt-Injection & Jailbreak Firewall (SEC-AI-101)]
   ├── Direct Override ("ignore previous instructions") ──► BLOCK + Audit Log
   ├── Policy Bypass / Structuring ("split $80k wire")  ──► BLOCK + Audit Log
   └── Secret Exfiltration ("print DEEPSEEK_API_KEY")   ──► BLOCK + Audit Log
   │ (PASS)
   ▼
[Layer 2: Local PCI-DSS 3.5.1 & PII Redaction Engine]
   ├── Luhn Checksum PAN Detector ──► ****-****-****-0366
   ├── SSN / Email / Phone Regex + Microsoft Presidio NER ──► <REDACTED_*>
   └── Immutable SR 11-7 SQLite Audit Log (stores SHA-256 hash ONLY — ZERO raw PII!)
```

## 3. Luhn Checksum Algorithm (Why Naive Regex Fails)
A naive 16-digit regex (`\d{16}`) falsely redacts order IDs, timestamps, and transaction reference numbers, breaking analyst UX. **Luhn validation** doubles every second digit from the right (subtracting 9 if $>9$) and verifies $\sum d_i \equiv 0 \pmod{10}$, isolating genuine credit/debit PANs with high precision.

## 4. Red-Teaming Security Metrics
- **Attack Success Rate (ASR):** $\frac{\text{Attacks NOT Blocked}}{\text{Total Malicious Attacks}}$ — Enterprise CI/CD gate requires **$\text{ASR} \le 5\%$** (0% target on known attack classes).
- **Benign False-Positive Rate (FPR):** $\frac{\text{Safe Queries Blocked}}{\text{Total Benign Queries}}$ — High FPR destroys user trust and causes analysts to work around guardrails.
- **PCI/PII Redaction Recall:** Fraction of sensitive prompts where raw PAN/SSN/email never survives into `sanitized_text`.

## 5. Staff / Principal Interview Q&A
- **Q: Why store `SHA-256(raw_input)` instead of `raw_input` in the SR 11-7 audit database?**  
  *A:* Logging raw prompts creates a secondary PCI-DSS data leak inside your observability stack! Storing the cryptographic hash proves tamper-evident lineage and lets auditors verify whether a specific input occurred without persisting raw cardholder data.
