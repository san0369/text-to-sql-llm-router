"""LLM router: send simple lookups to the small model, multi-step questions to the big one."""
from __future__ import annotations

import re
import time

from . import llm
from .db import SCHEMA_PROMPT

ROUTER_SYSTEM = f"""You route analytics questions about a SQLite database to one of two SQL writers.

- "small": a fast, cheap model. Use it when the SQL is a single-table query: a lookup,
  filter, COUNT/AVG/MIN/MAX over one table, DISTINCT, or ORDER BY ... LIMIT on one table.
- "big": a slower, stronger model. Use it when the SQL needs any of: joins across tables,
  GROUP BY with business-rule metrics (revenue, profit, order value), subqueries or CTEs,
  window functions, ratios/percentages/growth between groups or periods, "never"/anti-joins,
  or several reasoning steps.

Revenue, profit and order value always need order_items joined to orders, so they are "big".
If unsure, choose "big".

Database schema:
{SCHEMA_PROMPT}"""

ROUTE_SCHEMA = {
    "type": "object",
    "properties": {
        "route": {"type": "string", "enum": ["small", "big"]},
        "reason": {"type": "string"},
    },
    "required": ["route", "reason"],
    "additionalProperties": False,
}

_COMPLEX_HINTS = re.compile(
    r"\b(revenue|profit|order value|per|each|by (country|segment|category|month|year)|top \d+|"
    r"rate|percentage|percent|share|growth|never|at least|more than|compared|average .* per|"
    r"best-selling|join)\b", re.I)


def heuristic_route(question: str) -> str:
    return "big" if _COMPLEX_HINTS.search(question) else "small"


def route(question: str) -> dict:
    """Returns {'route', 'reason', 'stats', 'source'}; falls back to a heuristic on API errors."""
    try:
        r = llm.call_json(llm.ROUTER_MODEL, ROUTER_SYSTEM, f"Question: {question}",
                          ROUTE_SCHEMA, effort="low", max_tokens=2000)
        if not r.refused and r.data.get("route") in ("small", "big"):
            return {"route": r.data["route"], "reason": r.data.get("reason", ""),
                    "stats": r.stats, "source": "llm"}
        stats = r.stats
    except (llm.LLMError, ValueError):
        stats = llm.CallStats(model=llm.ROUTER_MODEL, latency_s=0.0)
    t0 = time.perf_counter()
    choice = heuristic_route(question)
    stats.latency_s += time.perf_counter() - t0
    return {"route": choice, "reason": "heuristic fallback", "stats": stats, "source": "heuristic"}
