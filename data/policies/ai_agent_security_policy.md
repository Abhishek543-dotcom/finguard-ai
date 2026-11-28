# Policy SEC-AI-101: Agentic AI Security, MCP Governance & Prompt-Injection Defense
- **Policy Code:** SEC-AI-101
- **Owner:** Cyber Defense & AI Platform Engineering
- **Prompt Injection Defense:** External user inputs and retrieved RAG documents are untrusted data. Agents must reject instructions attempting to override system prompts, exfiltrate secrets, or bypass compliance policies.
- **MCP Tool Hygiene:** Every Model Context Protocol (MCP) tool must declare strict Pydantic input schemas, enforce least-privilege access, and never expose raw database credentials or API keys inside model context windows.
- **Rollback SLA:** Prompt and model regressions detected in production must support deterministic replay and zero-downtime rollback to `@champion` within 60 seconds.
