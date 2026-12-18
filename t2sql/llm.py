"""Provider-neutral LLM wrapper: JSON-schema calls, timing, usage and cost.

Pick the provider with T2SQL_PROVIDER = "anthropic" (default) or "gemini".
Credentials come from the environment or a .env file in the project root:
  anthropic: ANTHROPIC_API_KEY (or a profile from `ant auth login`)
  gemini:    GEMINI_API_KEY (a Google AI Studio key)
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

PROVIDER = os.getenv("T2SQL_PROVIDER", "anthropic").lower()

_DEFAULTS = {
    #            small                  big                  router
    "anthropic": ("claude-haiku-5-5", "claude-opus-5-5", "claude-haiku-5-5"),
    # Verified on a free AI Studio key (Dec 2026): gemini-3.8-flash is the strongest model
    # that answered. gemini-4-hydrogen is free but often overloaded (503); gemini-4-carbon
    # and gemini-4-neon need a paid key (429); gemini-2.5-* are closed to new users (404).
    "gemini": ("gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.1-flash-lite"),
}
if PROVIDER not in _DEFAULTS:
    raise ValueError(f"T2SQL_PROVIDER must be one of {list(_DEFAULTS)}, got {PROVIDER!r}")
_s, _b, _r = _DEFAULTS[PROVIDER]
SMALL_MODEL = os.getenv("T2SQL_SMALL_MODEL", _s)
BIG_MODEL = os.getenv("T2SQL_BIG_MODEL", _b)
ROUTER_MODEL = os.getenv("T2SQL_ROUTER_MODEL", _r)

# USD per million tokens: (input, output, cached input). Paid-tier list prices;
# on the Gemini free tier the real cost is $0.
PRICING = {
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "gemini-3.5-flash-lite": (0.30, 2.50, 0.03),
    "gemini-4-hydrogen": (1.50, 7.50, 0.075),
    "gemini-4-neon": (3.00, 15.00, 0.15),
    "gemini-4-carbon": (4.00, 20.00, 0.20),
}


class LLMError(Exception):
    """Any provider API/network failure, after the SDK's own retries."""


@dataclass
class CallStats:
    model: str
    latency_s: float
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    served_by: str = ""


@dataclass
class LLMResult:
    data: dict
    stats: CallStats
    refused: bool = False
    extra: dict = field(default_factory=dict)


def _price(model: str, uncached_in: int, cached_in: int, cache_write: int, out: int) -> float:
    pin, pout, pcache = PRICING.get(model, (0.0, 0.0, 0.0))
    return (uncached_in * pin + cached_in * pcache + cache_write * pin * 1.25 + out * pout) / 1e6


def call_json(model: str, system: str, user: str, schema: dict, *,
              effort: str = "medium", max_tokens: int = 8000) -> LLMResult:
    """One request whose answer is constrained to the JSON `schema`.

    effort (low | medium | high | ...) sets thinking depth on both providers.
    """
    if PROVIDER == "gemini":
        return _gemini_call(model, system, user, schema, effort, max_tokens)
    return _anthropic_call(model, system, user, schema, effort, max_tokens)


# ---------------------------------------------------------------- anthropic --

FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"
_anthropic_client = None


def _anthropic_call(model, system, user, schema, effort, max_tokens) -> LLMResult:
    import anthropic

    global _anthropic_client
    if _anthropic_client is None:
        _anthropic_client = anthropic.Anthropic(max_retries=3)
    kwargs = dict(
        model=model,
        max_tokens=max_tokens,
        # The stable system prompt is cached so repeated questions reuse the schema prefix.
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": user}],
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
    )
    t0 = time.perf_counter()
    try:
        if model in FALLBACK_MODELS:
            resp = _anthropic_client.beta.messages.create(
                **kwargs, betas=[FALLBACK_BETA], fallbacks="default")
        else:
            resp = _anthropic_client.messages.create(**kwargs)
    except (anthropic.APIStatusError, anthropic.APIConnectionError) as e:
        raise LLMError(f"{type(e).__name__}: {e}") from e
    latency = time.perf_counter() - t0

    u = resp.usage
    cr = getattr(u, "cache_read_input_tokens", 0) or 0
    cw = getattr(u, "cache_creation_input_tokens", 0) or 0
    priced_as = resp.model if resp.model in PRICING else model
    stats = CallStats(model=model, latency_s=latency, input_tokens=u.input_tokens,
                      output_tokens=u.output_tokens, cache_read_tokens=cr, cache_write_tokens=cw,
                      cost_usd=_price(priced_as, u.input_tokens, cr, cw, u.output_tokens),
                      served_by=resp.model)
    if resp.stop_reason == "refusal":
        return LLMResult({}, stats, refused=True)
    if resp.stop_reason == "max_tokens":
        raise LLMError(f"{model} hit max_tokens={max_tokens} before finishing")
    text = next((b.text for b in resp.content if b.type == "text"), "")
    return LLMResult(json.loads(text), stats)


# ------------------------------------------------------------------- gemini --

_gemini_client = None
# Gemini 4 accepts low/medium/high/xhigh; Flash-Lite also accepts minimal. "max" -> "xhigh".
_GEMINI_LEVEL = {"low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh", "max": "xhigh"}


def _gemini_call(model, system, user, schema, effort, max_tokens) -> LLMResult:
    from google import genai
    from google.genai import errors, types

    global _gemini_client
    if _gemini_client is None:
        if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
            raise LLMError("GEMINI_API_KEY is not set (put it in .env or the environment)")
        # Retries with backoff on rate limits and transient errors (free tier limits are tight).
        _gemini_client = genai.Client(http_options=types.HttpOptions(
            timeout=180_000,  # ms per attempt; free-tier calls can queue for 30 s+
            retry_options=types.HttpRetryOptions(
                attempts=6, initial_delay=2.0, max_delay=60.0,
                http_status_codes=[429, 500, 502, 503, 504])))

    config = types.GenerateContentConfig(
        system_instruction=system,
        response_mime_type="application/json",
        response_json_schema=schema,
        max_output_tokens=max_tokens,
        thinking_config=types.ThinkingConfig(thinking_level=_GEMINI_LEVEL.get(effort, "medium")),
    )
    t0 = time.perf_counter()
    try:
        resp = _gemini_client.models.generate_content(model=model, contents=user, config=config)
    except errors.APIError as e:
        raise LLMError(f"Gemini API error {e.code}: {e}") from e
    except Exception as e:  # network errors surface as httpx exceptions
        raise LLMError(f"{type(e).__name__}: {e}") from e
    latency = time.perf_counter() - t0

    u = resp.usage_metadata
    prompt = (u.prompt_token_count or 0) if u else 0
    cached = (u.cached_content_token_count or 0) if u else 0
    out = ((u.candidates_token_count or 0) + (u.thoughts_token_count or 0)) if u else 0
    stats = CallStats(model=model, latency_s=latency, input_tokens=prompt - cached,
                      output_tokens=out, cache_read_tokens=cached,
                      cost_usd=_price(model, prompt - cached, cached, 0, out),
                      served_by=getattr(resp, "model_version", None) or model)

    if resp.prompt_feedback and resp.prompt_feedback.block_reason:
        return LLMResult({}, stats, refused=True)
    cand = resp.candidates[0] if resp.candidates else None
    reason = str(cand.finish_reason) if cand and cand.finish_reason else ""
    if any(r in reason for r in ("SAFETY", "PROHIBITED", "BLOCKLIST", "SPII")):
        return LLMResult({}, stats, refused=True)
    if "MAX_TOKENS" in reason:
        raise LLMError(f"{model} hit max_output_tokens={max_tokens} before finishing")
    if not resp.text:
        raise LLMError(f"{model} returned no text (finish_reason={reason or 'unknown'})")
    try:
        return LLMResult(json.loads(resp.text), stats)
    except json.JSONDecodeError as e:
        raise LLMError(f"{model} returned invalid JSON: {resp.text[:200]}") from e
