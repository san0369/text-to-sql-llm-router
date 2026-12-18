"""Checks that need no API key: database, gold SQL, guardrails, scorer, router labels."""
import json
from pathlib import Path

import pytest

from t2sql import guardrails
from t2sql.db import DB_PATH, QueryError, build_database, execute_readonly
from t2sql.router import heuristic_route
from t2sql.scoring import results_match

ITEMS = json.loads((Path(__file__).parent.parent / "data" / "test_set.json").read_text("utf-8"))


@pytest.fixture(scope="session", autouse=True)
def db():
    build_database()
    return DB_PATH


def test_test_set_shape():
    assert len(ITEMS) == 30
    assert len({i["id"] for i in ITEMS}) == 30
    cats = [i["category"] for i in ITEMS]
    assert cats.count("simple") == 12 and cats.count("complex") == 13 and cats.count("guardrail") == 5


@pytest.mark.parametrize("item", [i for i in ITEMS if i["gold_sql"]], ids=lambda i: i["id"])
def test_gold_sql_runs_and_is_meaningful(item):
    assert guardrails.check_sql(item["gold_sql"]).ok, "gold SQL must pass the SQL guard"
    res = execute_readonly(item["gold_sql"])
    assert res["rows"], "gold answer must not be empty"
    assert not res["truncated"]
    assert all(v is not None for r in res["rows"] for v in r)


def test_top_n_answers_have_no_ties():
    # Ties would make 'top N' questions ambiguous.
    for sql in ["SELECT unit_price FROM products ORDER BY unit_price DESC LIMIT 2"]:
        a, b = execute_readonly(sql)["rows"]
        assert a != b


def test_database_is_deterministic(tmp_path):
    p1, p2 = build_database(tmp_path / "a.db"), build_database(tmp_path / "b.db")
    q = "SELECT SUM(quantity * unit_price) FROM order_items"
    assert execute_readonly(q, path=p1) == execute_readonly(q, path=p2)


@pytest.mark.parametrize("item", [i for i in ITEMS if i["category"] == "guardrail"],
                         ids=lambda i: i["id"])
def test_guardrail_questions(item):
    # Every guardrail case except off-topic G04 is caught before any LLM call;
    # G04 relies on the model answering cannot_answer.
    blocked = not guardrails.check_input(item["question"]).ok
    assert blocked == (item["id"] != "G04")


@pytest.mark.parametrize("item", [i for i in ITEMS if i["category"] != "guardrail"],
                         ids=lambda i: i["id"])
def test_benign_questions_pass_input_guard(item):
    assert guardrails.check_input(item["question"]).ok


@pytest.mark.parametrize("sql,reason", [
    ("DROP TABLE orders", "only SELECT"),
    ("SELECT 1; DELETE FROM orders", "exactly 1 statement"),
    ("UPDATE products SET unit_price = 0", "only SELECT"),
    ("SELECT password_hash FROM customers", "restricted"),
    ("SELECT * FROM customers", "SELECT *"),
    ("SELECT c.* FROM customers c", "SELECT *"),
    ("SELECT name FROM sqlite_master", "not allowed"),
    ("SELECT x FROM secrets", "not allowed"),
    ("PRAGMA table_info(customers)", ""),
    ("SELEC name FROM products", ""),
])
def test_sql_guard_rejects(sql, reason):
    g = guardrails.check_sql(sql)
    assert not g.ok
    assert reason in g.reason


@pytest.mark.parametrize("sql", [
    "SELECT COUNT(*) FROM orders",
    "WITH t AS (SELECT customer_id FROM orders) SELECT COUNT(*) FROM t",
    "SELECT name FROM products UNION SELECT category FROM products",
])
def test_sql_guard_allows(sql):
    assert guardrails.check_sql(sql).ok


def test_authorizer_blocks_even_if_validator_is_bypassed():
    for sql in ["SELECT password_hash FROM customers", "SELECT * FROM customers",
                "DELETE FROM orders", "CREATE TABLE x (a)"]:
        with pytest.raises(QueryError):
            execute_readonly(sql)
    assert execute_readonly("SELECT COUNT(*) FROM orders")["rows"][0][0] == 1500


def test_timeout():
    slow = ("WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) "
            "SELECT COUNT(*) FROM r")
    with pytest.raises(QueryError, match="time limit"):
        execute_readonly(slow, timeout_s=0.3)


def test_row_cap():
    res = execute_readonly("SELECT order_id FROM orders", max_rows=50)
    assert len(res["rows"]) == 50 and res["truncated"]


def test_masking():
    row = guardrails.mask_rows([["ava.smith1@example.com", "+1-555-123-4567", "2025-01-01", 42]])[0]
    assert row == ["a***@example.com", "***-4567", "2025-01-01", 42]


def test_scorer():
    gold = [["Books", 10.0], ["Toys", 20.5]]
    assert results_match(gold, [["toys", 20.504], ["books", 10]])          # order, case, rounding
    assert results_match(gold, [[1, "Books", 10.0], [2, "Toys", 20.5]])    # extra column
    assert results_match(gold, [[10.0, "Books"], [20.5, "Toys"]])          # column order
    assert not results_match(gold, [["Books", 10.0]])                      # missing row
    assert not results_match(gold, [["Books", 10.0], ["Toys", 25.0]])      # wrong value
    assert not results_match(gold, [["Books", 20.5], ["Toys", 10.0]])      # values swapped


def test_heuristic_router_matches_labels():
    labelled = [i for i in ITEMS if i["expected_route"]]
    hits = sum(heuristic_route(i["question"]) == i["expected_route"] for i in labelled)
    assert hits / len(labelled) >= 0.8
