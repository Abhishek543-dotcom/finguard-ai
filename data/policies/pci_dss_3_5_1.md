# Policy PCI-3.5.1: Primary Account Number (PAN) Protection
- **Policy Code:** PCI-3.5.1
- **Owner:** Enterprise Information Security & Payment Risk
- **Requirement:** Primary Account Numbers (PANs) must be rendered unreadable anywhere they are stored, logged, or transmitted to external AI inference providers.
- **Masking Standard:** Display at most the first six and last four digits (preferred: mask all digits except the last 4, e.g., `****-****-****-4242`).
- **AI Control:** All prompts containing 13-to-19-digit Luhn-valid card numbers, SSNs, or personal emails must be redacted locally BEFORE invoking external LLM APIs.
