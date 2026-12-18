"""Execution-accuracy scoring: does the predicted query return the same data as the gold query?

Lenient in the ways that don't change the answer:
- row order is ignored;
- extra columns in the prediction are allowed (e.g. an id next to the name);
- column order and names are ignored;
- numbers match within 0.01 absolute or 0.01% relative (rounding differences).
"""
from __future__ import annotations

import itertools
import math


def _norm(v):
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return float(v)
    if v is None:
        return None
    s = str(v).strip()
    try:
        return float(s)
    except ValueError:
        return s.lower()


def _eq(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-4, abs_tol=0.011)
    return a == b


def _sort_key(v):
    if v is None:
        return (0, 0.0, "")
    if isinstance(v, float):
        return (1, round(v, 1), "")
    return (2, 0.0, v)


def _col(rows, i):
    return sorted((r[i] for r in rows), key=_sort_key)


def _same_multiset(a: list, b: list) -> bool:
    return len(a) == len(b) and all(_eq(x, y) for x, y in zip(a, b))


def results_match(gold_rows: list[list], pred_rows: list[list]) -> bool:
    gold = [[_norm(v) for v in r] for r in gold_rows]
    pred = [[_norm(v) for v in r] for r in pred_rows]
    if len(gold) != len(pred):
        return False
    if not gold:
        return True
    n_gold, n_pred = len(gold[0]), len(pred[0])
    if n_pred < n_gold:
        return False

    # Candidate prediction columns for each gold column, by value multiset.
    candidates = []
    for gi in range(n_gold):
        gcol = _col(gold, gi)
        cands = [pi for pi in range(n_pred) if _same_multiset(gcol, _col(pred, pi))]
        if not cands:
            return False
        candidates.append(cands)

    gold_sorted = sorted(gold, key=lambda r: [_sort_key(v) for v in r])
    for mapping in itertools.islice(itertools.product(*candidates), 500):
        if len(set(mapping)) != len(mapping):
            continue
        proj = sorted(([r[i] for i in mapping] for r in pred),
                      key=lambda r: [_sort_key(v) for v in r])
        if all(_eq(a, b) for g, p in zip(gold_sorted, proj) for a, b in zip(g, p)):
            return True
    return False
