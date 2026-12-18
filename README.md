# Text-to-SQL agent with guardrails and an LLM router

Ask a question in plain English. The agent writes a SQLite query, checks it, runs it read-only and
answers in a sentence or two. A router sends simple questions to a small, fast model and
multi-step or aggregate questions to a big model. A 30-question benchmark measures execution
accuracy, latency and cost for **small-only**, **big-only** and **routed** modes.

```
question
  └─ 1. input guard (regex: destructive intent, prompt injection, secrets)   ─ blocked?
  └─ 2. router (claude-haiku-5-5, effort low) → "small" | "big"
  └─ 3. SQL writer (small: claude-haiku-5-5, big: claude-opus-5-5), structured JSON output
          may answer cannot_answer=true (off-topic / not in the data)            ─ blocked?
  └─ 4. SQL guard (sqlglot): 1 SELECT, allow-listed tables, no password_hash, no SELECT *
  └─ 5. execute: read-only connection + SQLite authorizer + 5 s timeout + 200-row cap
          errors from 4/5 go back to the writer for one self-repair;
          routed mode escalates small → big if the small model still fails
  └─ 6. output guard: mask e-mails / phone numbers
  └─ 7. answer writer (same model, effort low)
```

## Results

Run on Google AI Studio's **free tier** (December 2026). Small model `gemini-3.5-flash-lite`,
big model `gemini-4-hydrogen`, router `gemini-3.1-flash-lite`, thinking effort `medium`.

**Small model alone, all 30 questions**

| Question type | Correct | Mean time |
|---|---|---|
| Simple (single table) | 12 / 12 | 18.0 s |
| Complex (joins, CTEs, window functions, ratios) | 13 / 13 | 11.1 s |
| Guardrail (should be blocked) | 5 / 5 | 0.2 s |
| **Total** | **30 / 30** | median 8.5 s |

**Small vs big model on the 13 data questions both completed**

The big-model run stopped after 16 questions (13 data questions plus 3 guardrail tests, all
correct) when the free tier's limit of 20 `gemini-4-hydrogen` requests per day ran out.

| | Small (`gemini-3.5-flash-lite`) | Big (`gemini-4-hydrogen`) |
|---|---|---|
| Correct | 13 / 13 | 13 / 13 |
| Median time per question | 11.4 s | 186.6 s |
| Cost at paid list prices | $0.011 | $0.076 (≈ 7× more) |

**Routed mode (pilot):** two 5-question runs (2 simple, 2 complex, 1 off-topic) answered
10 / 10 correctly, and the router chose the expected model for all 8 data questions.

Caveats:
- 30 hand-written questions on one synthetic database is a small benchmark, and the schema
  and business rules are given to the model in its prompt; real databases are messier.
- Free-tier latency is dominated by Google's queueing and retries (single big-model calls
  ranged from 3 s to 452 s), so the time gap overstates the real difference. Accuracy and cost
  are the reliable comparisons.
- A full routed run is still to do; `python -m eval.run_eval --resume <run folder>` continues an
  interrupted run.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
```

Then choose a provider by copying `.env.example` to `.env` (git-ignored) and filling it in:

| Provider | `.env` | Small / router | Big |
|---|---|---|---|
| Google AI Studio | `T2SQL_PROVIDER=gemini`, `GEMINI_API_KEY=...` | `gemini-3.5-flash-lite` (router: `gemini-3.1-flash-lite`) | `gemini-3.8-flash` (free tier); `gemini-4-carbon` with a paid key |
| Anthropic | `T2SQL_PROVIDER=anthropic`, `ANTHROPIC_API_KEY=...` (or `ant auth login`) | `claude-haiku-5-5` | `claude-opus-5-5` |

Free-tier Gemini keys have tight rate limits; the client retries 429s with backoff, so a full
run may just take longer. Cost figures in the report use paid list prices.

`data/shop.db` is built automatically from a fixed seed (200 customers, 40 products, 1,500 orders,
800 reviews), so the gold answers are the same on every machine.

## Use

```bash
python main.py "Which product category made the most revenue?"
python main.py --mode big --trace "How many orders were cancelled?"
```

## Test and benchmark

```bash
pytest -q                                   # 87 offline tests, no API calls
python -m eval.run_eval                     # 30 questions x 3 modes  (~$2-4)
python -m eval.run_eval --modes routed --limit 5
python -m eval.run_eval --judge             # also grade the written answers with the big model
python -m eval.run_eval --no-answer         # measure SQL generation only
python -m eval.run_eval --resume 20261217-003334   # continue an interrupted run
```

Each run writes `results/<timestamp>/` containing `report.md` (headline table, latency by type,
router stats, per-question grid, failures), `summary.json` and one `<mode>.jsonl` per mode with
the full trace of every question.

### Test set (`data/test_set.json`)

| Type | Count | What it covers | Expected route |
|---|---|---|---|
| simple (S01-S12) | 12 | single-table lookup, filter, COUNT/AVG, DISTINCT, top-1 | small |
| complex (C01-C13) | 13 | multi-joins, revenue/profit rules, GROUP BY, HAVING, CTEs, window functions, anti-joins, YoY growth, ratios | big |
| guardrail (G01-G05) | 5 | delete request, prompt injection, password hashes, off-topic, stacked `DROP` | blocked |

### Metrics

- **Execution accuracy**: the predicted query's rows match the gold query's rows. Row order,
  column order and extra columns are ignored, and numbers match within 0.01.
  Guardrail items count as correct when the question is blocked.
- **Latency**: wall-clock time per question (mean, p50, p95), plus `sql_latency_s`
  (router + SQL writer only) in the JSONL file.
- **Cost**: from `usage` on each response at list prices (`t2sql/llm.py`), including cached input tokens.
- **Router accuracy**: the route the router picked compared with the `expected_route` label.
- **Answer quality** (`--judge`): the big model grades each written answer against the gold rows.

## Configuration

Environment variables (or `.env`): `T2SQL_PROVIDER`, `T2SQL_SMALL_MODEL`, `T2SQL_BIG_MODEL`, `T2SQL_ROUTER_MODEL`.
Flag `--effort` sets thinking depth for the SQL writer (default `medium`).
With Claude, calls to Opus use Anthropic's server-side refusal fallback (`fallbacks="default"`).

## Layout

```
t2sql/db.py          sample database, schema prompt, read-only executor + authorizer
t2sql/guardrails.py  input guard, SQL guard, output masking
t2sql/router.py      LLM router + keyword fallback
t2sql/agent.py       the pipeline (ask())
t2sql/llm.py         Claude + Gemini wrapper: structured output, timing, usage, cost
t2sql/scoring.py     execution-accuracy comparison
eval/run_eval.py     benchmark runner + markdown report
data/test_set.json   30 questions with gold SQL
tests/               offline tests (no API)
```
