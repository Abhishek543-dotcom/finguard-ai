"""Context Engineering Engine: Token-Budget Allocation, Prefix Caching & Pydantic Structured Output."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Dict, List, Type, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


def estimate_tokens(text: str) -> int:
    """Fast token count approximation (~1.33 tokens/word; exact tiktoken used if installed)."""
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return max(1, int(len(text.split()) * 1.33))


@dataclass
class ContextSection:
    name: str
    content: str
    priority: int  # 1 = highest (never drop, e.g., system policy), 5 = lowest
    cacheable_prefix: bool = False


class ContextBudgetAssembler:
    """Packs system rules, semantic memory, RAG chunks, and history inside a strict token budget.

    Orders static cacheable sections FIRST so LLM providers (DeepSeek, Anthropic, OpenAI) achieve
    Prefix / KV-Cache hits (up to 75-90% input token cost reduction!).
    """

    def __init__(self, max_context_tokens: int = 1200):
        self.max_context_tokens = max_context_tokens

    def assemble(self, sections: List[ContextSection]) -> Dict[str, object]:
        # Step 1: Select highest-priority sections within token budget
        by_priority = sorted(sections, key=lambda s: s.priority)
        selected: List[ContextSection] = []
        dropped: List[str] = []
        used_tokens = 0

        for sec in by_priority:
            toks = estimate_tokens(sec.content)
            if used_tokens + toks <= self.max_context_tokens:
                selected.append(sec)
                used_tokens += toks
            else:
                # Try compacting low-priority section to fit remaining budget
                remaining = self.max_context_tokens - used_tokens
                if remaining >= 25 and sec.priority <= 3:
                    words = sec.content.split()
                    trimmed = " ".join(words[: max(10, int(remaining / 1.4))]) + " ... [COMPACTED]"
                    selected.append(ContextSection(sec.name, trimmed, sec.priority, sec.cacheable_prefix))
                    used_tokens += estimate_tokens(trimmed)
                else:
                    dropped.append(sec.name)

        # Step 2: Reorder selected sections so cacheable static prefix comes FIRST!
        selected.sort(key=lambda s: (0 if s.cacheable_prefix else 1, s.priority))
        prompt_text = "\n\n".join(f"### [{s.name}]\n{s.content}" for s in selected)
        prefix_tokens = sum(estimate_tokens(s.content) for s in selected if s.cacheable_prefix)
        return {
            "prompt": prompt_text,
            "total_tokens": used_tokens,
            "cacheable_prefix_tokens": prefix_tokens,
            "prefix_cache_ratio": round(prefix_tokens / max(used_tokens, 1), 3),
            "included_sections": [s.name for s in selected],
            "dropped_sections": dropped,
        }


def parse_and_validate_structured_output(raw_llm_output: str, schema: Type[T]) -> T:
    """Extracts JSON from LLM output and enforces strict Pydantic schema validation."""
    cleaned = raw_llm_output.strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in model output: {cleaned[:120]}")
    try:
        data = json.loads(match.group(0))
        return schema.model_validate(data)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise ValueError(f"Structured output validation failed for {schema.__name__}: {exc}") from exc
