# Chapter 10: Production FastAPI Microservice, Semantic Caching & Agent SRE

> **Companion Notebook:** `notebooks/10_production_fastapi_caching_sre_and_showcase.ipynb`  
> **Production Modules:** `src/finguard/api.py`, `src/finguard/cache.py`  
> **Primary Stack:** FastAPI, Pydantic v2, SQLite Semantic Cache, Circuit Breakers, Canary Rollback

## 1. Executive Overview
Shipping a notebook is 20% of enterprise AI engineering; keeping an agent reliable, affordable, and safe at 2 AM is the other 80% (**SRE for Agents**). FinGuard's production gateway wraps the multi-agent core in four SRE defensive layers: **Security Firewall $\rightarrow$ Semantic Cache $\rightarrow$ Daily USD Budget Circuit Breaker $\rightarrow$ Zero-Downtime Canary Rollback**.

## 2. Semantic Caching Mathematics & Trade-Offs
Exact-match Redis caching misses slight phrasing variations (*"What is FIN-402?"* vs. *"Explain FIN-402 wire rule"*). **Semantic Caching** embeds the sanitized query $q \mapsto \hat{u}_q$ and checks cosine similarity against stored cache entries:
$$\text{Hit} \iff \max_{i} (\hat{u}_q \cdot \hat{u}_i) \ge \tau_{\text{cache}} \quad (\text{default } \tau_{\text{cache}} = 0.92)$$
- **Speedup:** Drops response latency from ~800–2,000 ms (LLM API) to **< 10 ms** at **$0.00** token cost.
- **Critical Safety Rule:** Never cache **transactional** or **user-private** state across different amounts or accounts! `api.py` includes `amount_usd` in the cache key and skips caching whenever `requires_hitl == True`.

## 3. Agent SRE Controls & SLOs
```text
Request ──► [Firewall] ──► [Semantic Cache] ──(MISS)──► [USD Budget Circuit Breaker]
               │                  │                             │ (OPEN -> HTTP 503 / Local LoRA)
           (BLOCKED)          (<10ms HIT)                       ▼
                                                       [Canary Traffic Split]
                                                        ├── 90% @champion
                                                        └── 10% @challenger ◄── POST /v1/canary/rollback (instant 0%)
```

| SRE Pattern | Failure Prevented | Implementation in `finguard` |
| :--- | :--- | :--- |
| **Token-Spend Circuit Breaker** | Runaway agent loop draining API credits overnight | `cache.py`: Hard SQLite daily USD ledger trips `HTTP 503` at `DAILY_BUDGET_CAP_USD` |
| **Canary Deployment & Instant Rollback** | Prompt regression impacting 100% of users | `api.py`: `POST /v1/canary/rollback` drops challenger split to `0%` in <1 second |
| **Async HITL Queue** | High-value wire executing without compliance review | `POST /v1/analyze` returns `PAUSED_FOR_HITL`; `POST /v1/hitl/approve` resumes with `approver_id` |

## 4. Staff / Principal Interview Q&A
- **Q: What happens if your semantic cache threshold $\tau$ is set too low (e.g., 0.78)?**  
  *A:* False cache hits! A query asking about a "$200 domestic wire" could erroneously return the cached response for a "$200,000 international wire." Keep $\tau \ge 0.92$, restrict caching to static policy FAQs, and include key numeric parameters in the cache key.
