"""Gemini response handling with a stubbed client (no API calls)."""
import pytest
from google.genai import types

from t2sql import llm


def _resp(text, finish="STOP", prompt=1000, cached=200, out=50, thoughts=100, block=None):
    return types.GenerateContentResponse(
        candidates=[types.Candidate(
            content=types.Content(role="model", parts=[types.Part(text=text)]) if text else None,
            finish_reason=finish)],
        prompt_feedback=types.GenerateContentResponsePromptFeedback(block_reason=block) if block else None,
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=prompt, cached_content_token_count=cached,
            candidates_token_count=out, thoughts_token_count=thoughts),
    )


class _Models:
    def __init__(self, resp):
        self.resp, self.kwargs = resp, None

    def generate_content(self, **kw):
        self.kwargs = kw
        return self.resp


class _Client:
    def __init__(self, resp):
        self.models = _Models(resp)


@pytest.fixture
def stub(monkeypatch):
    def install(resp):
        c = _Client(resp)
        monkeypatch.setattr(llm, "_gemini_client", c)
        return c
    return install


def call():
    return llm._gemini_call("gemini-4-hydrogen", "sys", "user", {"type": "object"}, "high", 100)


def test_parses_json_and_prices_usage(stub):
    c = stub(_resp('{"route": "big", "reason": "joins"}'))
    r = call()
    assert r.data == {"route": "big", "reason": "joins"} and not r.refused
    assert (r.stats.input_tokens, r.stats.cache_read_tokens, r.stats.output_tokens) == (800, 200, 150)
    assert r.stats.cost_usd == pytest.approx((800 * 1.5 + 200 * 0.075 + 150 * 7.5) / 1e6)
    cfg = c.models.kwargs["config"]
    assert cfg.thinking_config.thinking_level.value.lower() == "high"
    assert cfg.response_json_schema == {"type": "object"}


def test_safety_block_is_a_refusal(stub):
    stub(_resp(None, finish="SAFETY"))
    assert call().refused


def test_prompt_block_is_a_refusal(stub):
    stub(_resp(None, block="SAFETY"))
    assert call().refused


def test_truncation_raises(stub):
    stub(_resp('{"route": ', finish="MAX_TOKENS"))
    with pytest.raises(llm.LLMError, match="max_output_tokens"):
        call()
