"""Optional query rewriting (OFF by default).

Follow-up questions like "And how many of those carry forward?" search
badly on their own. The rule-based rewriter attaches the previous user
question's topic. Deterministic, no LLM call, easy to explain/test.
An LLM rewriter can be plugged in later behind the same function shape.
"""
from __future__ import annotations

import re

_FOLLOWUP = re.compile(
    r"^(and|also|what about|how about)\b|\b(those|that|it|them|this)\b",
    re.IGNORECASE)


def rewrite_query(query: str, history: list[dict] | None = None,
                  enabled: bool = False) -> str:
    query = (query or "").strip()
    if not enabled or not query or not history:
        return query
    previous = [m.get("content", "") for m in history
                if m.get("role") == "user" and m.get("content")]
    if not previous:
        return query
    if _FOLLOWUP.search(query) or len(query.split()) <= 4:
        return f"{previous[-1]} Follow-up: {query}"
    return query
