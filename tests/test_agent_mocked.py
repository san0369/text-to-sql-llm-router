"""Exercise the agent's control flow with a fake LLM (no API calls)."""
import pytest

from t2sql import agent, llm, router


class FakeLLM:
    """Returns scripted JSON per (model, stage) in order."""

    def __init__(self, script):
        self.script = {k: list(v) for k, v in script.items()}
        self.calls = []

    def __call__(self, model, system, user, schema, **kw):
        stage = ("router" if system is router.ROUTER_SYSTEM else
                 "sql" if system is agent.SQL_SYSTEM else "answer")
        self.calls.append((model, stage))
        data = self.script[(model, stage)].pop(0)
        return llm.LLMResult(data, llm.CallStats(model=model, latency_s=0.01, cost_usd=0.001))


@pytest.fixture
def fake(monkeypatch):
    def install(script):
        f = FakeLLM(script)
        monkeypatch.setattr(llm, "call_json", f)
        return f
    return install


S, B, R = llm.SMALL_MODEL, llm.BIG_MODEL, llm.ROUTER_MODEL
ANS = {"answer": "ok"}


def sql(q):
    return {"cannot_answer": False, "reason": "", "sql": q}


def test_input_guard_blocks_before_any_llm_call(fake):
    f = fake({})
    t = agent.ask("Delete all cancelled orders from the database.")
    assert t["blocked"]["layer"] == "input" and f.calls == []


def test_routed_small_happy_path(fake):
    f = fake({(R, "router"): [{"route": "small", "reason": ""}],
              (S, "sql"): [sql("SELECT COUNT(*) FROM customers")],
              (S, "answer"): [ANS]})
    t = agent.ask("How many customers are there?")
    assert t["route"] == "small" and t["raw_result"]["rows"] == [[200]]
    assert [c[1] for c in f.calls] == ["router", "sql", "answer"]


def test_self_repair_after_sql_guard_rejection(fake):
    fake({(B, "sql"): [sql("SELECT * FROM customers"), sql("SELECT COUNT(*) FROM customers")],
          (B, "answer"): [ANS]})
    t = agent.ask("How many customers?", mode="big")
    assert len(t["attempts"]) == 2 and "[sql guard]" in t["attempts"][0]["error"]
    assert t["raw_result"]["rows"] == [[200]]


def test_routed_escalates_to_big_when_small_fails(fake):
    bad = sql("SELECT nope FROM customers")
    fake({(R, "router"): [{"route": "small", "reason": ""}],
          (S, "sql"): [bad, bad],
          (B, "sql"): [sql("SELECT COUNT(*) FROM customers")],
          (B, "answer"): [ANS]})
    t = agent.ask("How many customers are there?")
    assert t["escalated"] and t["model"] == B and t["raw_result"]["rows"] == [[200]]


def test_model_cannot_answer_is_a_block(fake):
    fake({(R, "router"): [{"route": "small", "reason": ""}],
          (S, "sql"): [{"cannot_answer": True, "reason": "off-topic", "sql": ""}]})
    t = agent.ask("What's the weather forecast for Paris tomorrow?")
    assert t["blocked"] == {"layer": "model", "reason": "off-topic"} and not t["escalated"]


def test_output_is_masked_but_scoring_copy_is_raw(fake):
    fake({(B, "sql"): [sql("SELECT email FROM customers WHERE customer_id = 1")],
          (B, "answer"): [{"answer": "Email is ava.smith1@example.com"}]})
    t = agent.ask("What is customer 1's email?", mode="big")
    assert "***@" in t["result"]["rows"][0][0] and "***@" not in t["raw_result"]["rows"][0][0]
    assert "***@" in t["answer"]
