# Chapter 06: Model Context Protocol (MCP) Server, Client & Enterprise Tool Governance

> **Companion Notebook:** `notebooks/06_mcp_server_client_tool_governance.ipynb`  
> **Production Module:** `src/finguard/mcp_server.py`  
> **Primary Stack:** `mcp` SDK, `FastMCP`, JSON-RPC 2.0, Pydantic v2

## 1. Executive Overview
Before MCP, connecting $M$ AI agents/IDEs to $N$ internal enterprise data sources (Snowflake, ServiceNow, Fraud ML APIs, Policy Stores) required building and maintaining $M \times N$ bespoke glue wrappers. **Model Context Protocol (MCP)**—now the de facto vertical standard across every major AI ecosystem—collapses that to $M + N$ by defining a universal JSON-RPC 2.0 interface between an AI **Host/Client** and standardized **MCP Servers**.

## 2. Protocol Architecture & Primitives
```text
┌─────────────────────────────┐         JSON-RPC 2.0          ┌─────────────────────────────────┐
│  AI Host (LangGraph / IDE)  │ ◄──── (stdio / Streamable ──► │  FinGuard MCP Server            │
│    └── MCP Client Session   │           HTTP + SSE)         │   ├── Tools (Active Functions)  │
└─────────────────────────────┘                               │   ├── Resources (Read-Only URIs)│
                                                              │   └── Prompts (Templates)       │
                                                              └─────────────────────────────────┘
```
- **Tools (`@mcp.tool()`):** Model-controlled executable actions (`score_transaction_fraud`, `lookup_policy_clause`, `search_compliance_graph`) with strict JSON Schema input contracts.
- **Resources (`@mcp.resource("compliance://audit-rules")`):** Application-controlled read-only context URIs.
- **Capability Negotiation (`session.initialize()`):** Client and server explicitly exchange supported protocol versions and capabilities before any tool call runs.

## 3. Enterprise Security & Tool-Use Hygiene (Policy SEC-AI-101)
1. **Strict Input Schemas (Pydantic):** Every tool parameter must define explicit bounds and regex patterns (`amount_usd > 0`, `counterparty_id` regex) so prompt-injected LLMs cannot smuggle SQL/shell payloads.
2. **Secret Isolation:** Database passwords, OAuth tokens, and MLflow credentials live exclusively inside the MCP server's runtime environment—never passed through LLM prompts or tool arguments.
3. **Least-Privilege Scoping:** Separate read-only diagnostic servers from state-mutating execution servers, requiring OAuth 2.1 scoped tokens or HITL gates for mutating tools.
4. **Tool Description Poisoning Defense:** Pin exact hashes/versions of third-party MCP tool manifests so a compromised external MCP server cannot silently inject hidden prompt instructions inside a tool's docstring.

## 4. Staff / Principal Interview Q&A
- **Q: When should you expose a capability as an MCP Tool vs. an A2A Agent?**  
  *A:* Use **MCP** for deterministic, stateless/request-response tools and data connectors (scoring a model, querying SQL, reading a doc). Use **A2A** (Chapter 12) when the remote endpoint has its own autonomous reasoning loop, long-running task state, or cross-team security boundary.
