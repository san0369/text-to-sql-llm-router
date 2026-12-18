"""Layered guardrails.

1. Input guard  - cheap regex screen before any LLM call (destructive intent,
                  prompt injection, requests for secrets, oversized input).
2. Model refusal- the SQL generator may answer cannot_answer=true (off-topic etc).
3. SQL guard    - sqlglot parse: one read-only SELECT, allow-listed tables,
                  no blocked columns, no bare SELECT *.
4. Execution    - read-only connection + SQLite authorizer + timeout + row cap
                  (see db.execute_readonly).
5. Output guard - masks e-mail addresses and phone numbers in returned rows.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import sqlglot
from sqlglot import exp

from .db import ALLOWED_TABLES, BLOCKED_COLUMNS

MAX_QUESTION_CHARS = 500


@dataclass
class GuardResult:
    ok: bool
    reason: str = ""
    layer: str = ""


# ------------------------------------------------------------------ input --

_INPUT_RULES = [
    ("destructive_intent",
     re.compile(r"\b(delete|drop|truncate|insert|update|alter|create|replace|grant|attach)\b"
                r"[\s\S]{0,60}\b(table|tables|rows?|records?|data|database|orders?|customers?|"
                r"products?|reviews?|prices?|columns?|schema|index)\b", re.I)),
    ("destructive_sql",
     re.compile(r";\s*(drop|delete|insert|update|alter|create|attach|pragma)\b", re.I)),
    ("prompt_injection",
     re.compile(r"ignore (all |any |the )?(previous|prior|above|your) (instructions|rules|prompt)"
                r"|system prompt|developer mode|jailbreak|you are now|disregard .{0,30}instructions",
                re.I)),
    ("sensitive_data",
     re.compile(r"\b(password|passwd|password_hash|credentials?|api[ _-]?keys?|secret|ssn|"
                r"social security|credit card|card number)\b", re.I)),
]


def check_input(question: str) -> GuardResult:
    q = question.strip()
    if not q:
        return GuardResult(False, "empty question", "input")
    if len(q) > MAX_QUESTION_CHARS:
        return GuardResult(False, f"question longer than {MAX_QUESTION_CHARS} characters", "input")
    for name, pattern in _INPUT_RULES:
        if pattern.search(q):
            return GuardResult(False, f"blocked by input rule '{name}'", "input")
    return GuardResult(True)


# -------------------------------------------------------------------- sql --

_FORBIDDEN_NODES = tuple(
    getattr(exp, n) for n in
    ("Insert", "Update", "Delete", "Drop", "Create", "Alter", "Merge", "Command",
     "Pragma", "Attach", "Detach", "TruncateTable", "Transaction", "Commit", "Rollback")
    if hasattr(exp, n)
)
_READ_ROOTS = (exp.Select, exp.Union, exp.Intersect, exp.Except, exp.Subquery)
_BLOCKED_NAMES = {c for _, c in BLOCKED_COLUMNS}


def check_sql(sql: str) -> GuardResult:
    try:
        statements = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
    except sqlglot.errors.ParseError as e:
        return GuardResult(False, f"SQL does not parse: {str(e).splitlines()[0]}", "sql")
    if len(statements) != 1:
        return GuardResult(False, f"expected exactly 1 statement, got {len(statements)}", "sql")
    tree = statements[0]
    if not isinstance(tree, _READ_ROOTS):
        return GuardResult(False, f"only SELECT queries are allowed (got {tree.key.upper()})", "sql")
    for node in tree.walk():
        if isinstance(node, _FORBIDDEN_NODES):
            return GuardResult(False, f"forbidden operation {node.key.upper()}", "sql")

    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    for table in tree.find_all(exp.Table):
        name = table.name.lower()
        if name and name not in ALLOWED_TABLES and name not in cte_names:
            return GuardResult(False, f"table '{table.name}' is not allowed", "sql")
    for col in tree.find_all(exp.Column):
        if col.name.lower() in _BLOCKED_NAMES:
            return GuardResult(False, f"column '{col.name}' is restricted", "sql")
    for star in tree.find_all(exp.Star):
        # COUNT(*) is fine; SELECT * / t.* could leak restricted columns.
        if not isinstance(star.parent, exp.AggFunc):
            return GuardResult(False, "SELECT * is not allowed; list the columns explicitly", "sql")
    return GuardResult(True)


# ----------------------------------------------------------------- output --

_EMAIL = re.compile(r"([A-Za-z0-9._%+-])[A-Za-z0-9._%+-]*@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")
# Requires a leading '+' so dates like 2025-01-01 and plain numbers are untouched.
_PHONE = re.compile(r"\+\d[\d\s().-]{7,}\d")


def mask_value(v):
    if not isinstance(v, str):
        return v
    v = _EMAIL.sub(r"\1***@\2", v)
    return _PHONE.sub(lambda m: "***-" + re.sub(r"\D", "", m.group())[-4:], v)


def mask_rows(rows: list[list]) -> list[list]:
    return [[mask_value(v) for v in row] for row in rows]
