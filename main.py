"""Ask the agent a question from the command line.

    python main.py "Which product category made the most revenue?"
    python main.py --mode big "..."      # force the big model
    python main.py --build-db            # recreate data/shop.db
"""
import argparse
import json

from t2sql import agent
from t2sql.db import build_database


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--mode", default="routed", choices=["routed", "small", "big"])
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--build-db", action="store_true")
    ap.add_argument("--trace", action="store_true", help="print the full trace as JSON")
    args = ap.parse_args()

    if args.build_db:
        print(f"Built {build_database()}")
        if not args.question:
            return
    if not args.question:
        ap.error("a question is required")

    t = agent.ask(args.question, mode=args.mode, effort=args.effort)
    if args.trace:
        t.pop("raw_result", None)
        print(json.dumps(t, indent=2, default=str))
        return
    if t["blocked"]:
        print(f"Blocked by {t['blocked']['layer']} guardrail: {t['blocked']['reason']}")
    elif t.get("error"):
        print(f"Failed: {t['error']}")
    else:
        print(f"Route: {t['route'] or args.mode} -> {t['model']}"
              f"{' (escalated)' if t['escalated'] else ''}")
        print(f"SQL:   {t['sql']}")
        print(f"Answer: {t['answer']}")
    print(f"Latency {t['latency_s']:.2f}s · cost ${t['cost_usd']:.4f}")


if __name__ == "__main__":
    main()
