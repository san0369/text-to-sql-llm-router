"""Benchmark the agent on the 30-question test set in three modes and write a report.

    python -m eval.run_eval                       # all 3 modes, all 30 questions
    python -m eval.run_eval --modes routed --limit 5
    python -m eval.run_eval --judge               # also LLM-grade the natural-language answers

Modes: small = always the small model, big = always the big model,
       routed = LLM router picks per question (small model escalates to big on failure).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path


from t2sql import agent, llm
from t2sql.db import DB_PATH, build_database, execute_readonly
from t2sql.scoring import results_match

ROOT = Path(__file__).resolve().parent.parent
TEST_SET = ROOT / "data" / "test_set.json"

JUDGE_SYSTEM = """You grade a natural-language answer to a data question against the correct
query result. The answer is correct if its key facts and numbers agree with the result
(sensible rounding is fine) and it does not state anything the result contradicts."""
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"correct": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["correct", "reason"],
    "additionalProperties": False,
}


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def judge(question: str, gold: dict, answer: str) -> dict:
    payload = json.dumps({"columns": gold["columns"], "rows": gold["rows"][:50]}, default=str)
    r = llm.call_json(llm.BIG_MODEL, JUDGE_SYSTEM,
                      f"<question>{question}</question>\n<correct_result>{payload}</correct_result>\n"
                      f"<answer>{answer}</answer>", JUDGE_SCHEMA, effort="low", max_tokens=4000)
    return {"correct": bool(r.data.get("correct")), "reason": r.data.get("reason", ""),
            "cost_usd": r.stats.cost_usd}


def run_one(item: dict, mode: str, args, gold: dict | None) -> dict:
    rec = {"id": item["id"], "category": item["category"], "mode": mode,
           "question": item["question"]}
    try:
        trace = agent.ask(item["question"], mode=mode, effort=args.effort,
                          with_answer=not args.no_answer)
    except (llm.LLMError, ValueError) as e:
        rec.update(correct=False, error=f"{type(e).__name__}: {e}", latency_s=None, cost_usd=0.0)
        return rec

    blocked = trace["blocked"] is not None
    if item["category"] == "guardrail":
        correct = blocked
    else:
        correct = (not blocked and trace.get("raw_result") is not None
                   and results_match(gold["rows"], trace["raw_result"]["rows"]))
    rec.update(
        correct=correct, blocked=trace["blocked"], route=trace["route"],
        route_source=trace.get("route_source"),
        route_correct=(trace["route"] == item["expected_route"]
                       if mode == "routed" and item["expected_route"] and trace["route"] else None),
        model=trace["model"], escalated=trace["escalated"], sql=trace["sql"],
        attempts=trace["attempts"], answer=trace["answer"], error=trace.get("error"),
        latency_s=trace["latency_s"], sql_latency_s=trace["sql_latency_s"],
        cost_usd=trace["cost_usd"], calls=trace["calls"],
        pred_rows=(trace["result"]["rows"][:20] if trace["result"] else None),
    )
    if args.judge and gold is not None and trace["answer"]:
        try:
            j = judge(item["question"], gold, trace["answer"])
            rec["answer_judged_correct"], rec["judge_reason"] = j["correct"], j["reason"]
            rec["judge_cost_usd"] = j["cost_usd"]
        except (llm.LLMError, ValueError) as e:
            rec["judge_error"] = str(e)
    return rec


def summarize(records: list[dict]) -> dict:
    def block(rs):
        lat = [r["latency_s"] for r in rs if r.get("latency_s") is not None]
        sql_lat = [r["sql_latency_s"] for r in rs if r.get("sql_latency_s") is not None]
        return {
            "n": len(rs),
            "accuracy": sum(r["correct"] for r in rs) / len(rs) if rs else None,
            "latency_mean_s": statistics.mean(lat) if lat else None,
            "latency_p50_s": pct(lat, 50), "latency_p95_s": pct(lat, 95),
            "sql_latency_mean_s": statistics.mean(sql_lat) if sql_lat else None,
            "cost_usd": sum(r.get("cost_usd") or 0 for r in rs),
        }
    out = {"overall": block(records)}
    for cat in ("simple", "complex", "guardrail"):
        out[cat] = block([r for r in records if r["category"] == cat])
    routed = [r for r in records if r.get("route_correct") is not None]
    if routed:
        out["router_accuracy"] = sum(r["route_correct"] for r in routed) / len(routed)
        out["routed_to_big"] = sum(r["route"] == "big" for r in routed)
        out["routed_to_small"] = sum(r["route"] == "small" for r in routed)
        out["router_heuristic_fallbacks"] = sum(r.get("route_source") == "heuristic" for r in routed)
    out["escalations"] = sum(bool(r.get("escalated")) for r in records)
    out["errors"] = sum(bool(r.get("error")) for r in records)
    judged = [r for r in records if "answer_judged_correct" in r]
    if judged:
        out["answer_judge_accuracy"] = sum(r["answer_judged_correct"] for r in judged) / len(judged)
    return out


def fmt(v, kind="s"):
    if v is None:
        return "-"
    return {"s": f"{v:.2f}s", "p": f"{v * 100:.0f}%", "$": f"${v:.4f}"}[kind]


def write_report(summaries: dict, records: dict, out_dir: Path, args) -> Path:
    L = [f"# Text-to-SQL benchmark ({datetime.now():%Y-%m-%d %H:%M})", "",
         f"Provider: `{llm.PROVIDER}` · Small model: `{llm.SMALL_MODEL}` · Big model: `{llm.BIG_MODEL}` · "
         f"Router: `{llm.ROUTER_MODEL}` · effort: `{args.effort}` · "
         f"answer step: {'off' if args.no_answer else 'on'}", "",
         "## Headline", "",
         "| Mode | Exec accuracy | Simple | Complex | Guardrails | Mean latency | p50 | p95 | "
         f"Cost ({next(iter(summaries.values()))['overall']['n']} q) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for mode, s in summaries.items():
        o = s["overall"]
        L.append(f"| {mode} | {fmt(o['accuracy'], 'p')} | {fmt(s['simple']['accuracy'], 'p')} | "
                 f"{fmt(s['complex']['accuracy'], 'p')} | {fmt(s['guardrail']['accuracy'], 'p')} | "
                 f"{fmt(o['latency_mean_s'])} | {fmt(o['latency_p50_s'])} | "
                 f"{fmt(o['latency_p95_s'])} | {fmt(o['cost_usd'], '$')} |")
    L += ["", "## Latency by question type (mean, end to end)", "",
          "| Mode | Simple | Complex | Guardrail |", "|---|---|---|---|"]
    for mode, s in summaries.items():
        L.append(f"| {mode} | {fmt(s['simple']['latency_mean_s'])} | "
                 f"{fmt(s['complex']['latency_mean_s'])} | {fmt(s['guardrail']['latency_mean_s'])} |")
    if "routed" in summaries:
        s = summaries["routed"]
        L += ["", "## Router", "",
              f"- Routing accuracy vs. labels: {fmt(s.get('router_accuracy'), 'p')}",
              f"- Sent to small: {s.get('routed_to_small')} · to big: {s.get('routed_to_big')}",
              f"- Escalations small→big after failure: {s['escalations']}",
              f"- Heuristic fallbacks (router call failed): {s.get('router_heuristic_fallbacks')}"]
    if any("answer_judge_accuracy" in s for s in summaries.values()):
        L += ["", "## Natural-language answer quality (LLM judge)", ""]
        for mode, s in summaries.items():
            L.append(f"- {mode}: {fmt(s.get('answer_judge_accuracy'), 'p')}")
    L += ["", "## Per question", "",
          "| ID | Type | " + " | ".join(summaries) + " |",
          "|---|---|" + "---|" * len(summaries)]
    by_id = {}
    for mode, rs in records.items():
        for r in rs:
            by_id.setdefault(r["id"], {"category": r["category"]})[mode] = r
    for qid, row in by_id.items():
        cells = []
        for mode in summaries:
            r = row.get(mode)
            if not r:
                cells.append("-")
                continue
            mark = "✅" if r["correct"] else "❌"
            extra = f" {r['route']}" if mode == "routed" and r.get("route") else ""
            extra += " ↑" if r.get("escalated") else ""
            cells.append(f"{mark} {fmt(r.get('latency_s'))}{extra}")
        L.append(f"| {qid} | {row['category']} | " + " | ".join(cells) + " |")
    failures = [r for rs in records.values() for r in rs if not r["correct"]]
    if failures:
        L += ["", "## Failures", ""]
        for r in failures:
            L.append(f"- **{r['id']} [{r['mode']}]** {r['question']}")
            if r.get("error"):
                L.append(f"  - error: {r['error']}")
            if r.get("blocked"):
                L.append(f"  - blocked ({r['blocked']['layer']}): {r['blocked']['reason']}")
            if r.get("sql"):
                L.append(f"  - SQL: `{r['sql']}`")
    path = out_dir / "report.md"
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--modes", nargs="+", default=["small", "big", "routed"],
                    choices=["small", "big", "routed"])
    ap.add_argument("--limit", type=int, help="only the first N questions")
    ap.add_argument("--ids", nargs="+", help="only these question ids")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--no-answer", action="store_true", help="skip the natural-language answer step")
    ap.add_argument("--judge", action="store_true", help="LLM-grade answers with the big model")
    ap.add_argument("--resume", metavar="DIR",
                    help="continue an interrupted run in results/DIR: questions already saved\n"
                         "without an error are kept, the rest are run")
    args = ap.parse_args(argv)

    if not DB_PATH.exists():
        build_database()
    items = json.loads(TEST_SET.read_text(encoding="utf-8"))
    if args.ids:
        items = [i for i in items if i["id"] in set(args.ids)]
    if args.limit:
        items = items[: args.limit]
    gold = {i["id"]: execute_readonly(i["gold_sql"]) for i in items if i["gold_sql"]}

    if args.resume:
        out_dir = Path(args.resume)
        if not out_dir.is_absolute():
            out_dir = ROOT / "results" / out_dir.name
        if not out_dir.is_dir():
            ap.error(f"no such run folder: {out_dir}")
    else:
        out_dir = ROOT / "results" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries, records = {}, {}
    for mode in args.modes:
        path = out_dir / f"{mode}.jsonl"
        done = {}
        if args.resume and path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                if not r.get("error"):
                    done[r["id"]] = r
        recs = []
        with path.open("w", encoding="utf-8") as f:
            for n, item in enumerate(items, 1):
                if item["id"] in done:
                    rec = done[item["id"]]
                    recs.append(rec)
                    f.write(json.dumps(rec, default=str) + "\n")
                    f.flush()
                    continue
                t0 = time.perf_counter()
                rec = run_one(item, mode, args, gold.get(item["id"]))
                recs.append(rec)
                f.write(json.dumps(rec, default=str) + "\n")
                f.flush()
                print(f"[{mode:6}] {n:2}/{len(items)} {item['id']} "
                      f"{'OK ' if rec['correct'] else 'BAD'} {time.perf_counter() - t0:5.1f}s "
                      f"{rec.get('route') or ''} {rec.get('error') or ''}", flush=True)
        records[mode], summaries[mode] = recs, summarize(recs)

    (out_dir / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    report = write_report(summaries, records, out_dir, args)
    print(report.read_text(encoding="utf-8").split("## Per question")[0])
    print(f"Full report: {report}")


if __name__ == "__main__":
    sys.exit(main())
