"""Fixes found by the first real-model pilot (Gemini, 2026-12-14) and the forensic review. No network."""
import asyncio
import math

import numpy as np
import pandas as pd

from bcmvp.analyze import H1_TERMS, prereg_model_verdict, prereg_summary
from bcmvp.core.llm import LLMClient, ModelSpec
from bcmvp.modules.choice import normalize_choice
from bcmvp.modules.costs import CostModel

L = {"A", "B", "C", "D", "NONE"}


def test_choice_normalization():
    for raw, want in [("C", "C"), ("Offer C", "C"), ("offer c", "C"), ("Option B", "B"), ("(D)", "D"), ("A.", "A"),
                      ("none", "NONE"), ("No purchase", "NONE"), ("NONE", "NONE")]:
        assert normalize_choice(raw, L) == want, raw
    for raw in [None, "", "E", "A or B", "I choose C", "Offer A and Offer B", "the cheapest one"]:
        assert normalize_choice(raw, L) is None, raw


def _client_with_reply(tmp_path, monkeypatch, data):
    monkeypatch.setenv("T_URL", "http://x")
    monkeypatch.setenv("T_KEY", "k")

    async def fake_post(self, url, headers, body):
        fake_post.calls += 1
        fake_post.body = body
        return data
    fake_post.calls = 0
    monkeypatch.setattr(LLMClient, "_post", fake_post)
    return LLMClient(tmp_path / "cache"), fake_post


def test_empty_reply_is_an_error_not_retried_not_cached(tmp_path, monkeypatch):
    data = {"choices": [{"message": {"content": ""}, "finish_reason": "length"}], "usage": {}}
    client, post = _client_with_reply(tmp_path, monkeypatch, data)
    spec = ModelSpec(name="m", provider="openai", model="m", base_url_env="T_URL", api_key_env="T_KEY")
    msgs = [{"role": "user", "content": "hi"}]
    r = asyncio.run(client.complete(spec, msgs))
    assert r.error and "EmptyReply" in r.error and post.calls == 1
    asyncio.run(client.complete(spec, msgs))
    assert post.calls == 2  # not served from cache


def test_anthropic_extra_is_filtered_and_empty_text_fails(tmp_path, monkeypatch):
    data = {"content": [{"type": "thinking", "thinking": "..."}], "stop_reason": "max_tokens", "usage": {}}
    client, post = _client_with_reply(tmp_path, monkeypatch, data)
    spec = ModelSpec(name="c", provider="anthropic", model="c", base_url_env="T_URL", api_key_env="T_KEY",
                     extra={"new_tokens_param": True, "batch_format": "x", "temperature": 0})
    r = asyncio.run(client.complete(spec, [{"role": "user", "content": "hi"}]))
    assert "new_tokens_param" not in post.body and "batch_format" not in post.body
    assert r.error and "max_tokens" in r.error


def _point_boot(term_pe: float, group_de: float, noise: float, n: int = 400, seed: int = 0):
    bp = -8.0
    rng = np.random.default_rng(seed)
    point = {"ln_price_rel": bp, **{t: 0.0 for t in H1_TERMS}}
    point["free_returns"] = -bp * math.log(1 + term_pe)
    point["group_any"] = bp * math.log(1 - group_de)  # discount_equivalent = 1 - exp(b/bp)
    boot = pd.DataFrame([{k: v + rng.normal(0, noise) for k, v in point.items()} for _ in range(n)])
    boot["ln_price_rel"] = bp
    return point, boot


def test_verdict_passes_clear_effects_and_fails_noisy_ones():
    v = prereg_model_verdict(*_point_boot(term_pe=0.10, group_de=0.10, noise=0.05))
    assert v["h1"] and v["h1_terms"]["free_returns"]["pass"] and v["h2"]["pass"]
    v = prereg_model_verdict(*_point_boot(term_pe=0.10, group_de=0.10, noise=1.0))  # same point, wide CI
    assert not v["h1"] and not v["h2"]["pass"]
    v = prereg_model_verdict(*_point_boot(term_pe=0.03, group_de=0.05, noise=0.01))  # precise but too small
    assert not v["h1"] and not v["h2"]["pass"]


def test_summary_states_outcome_only_for_confirmatory_size():
    v = prereg_model_verdict(*_point_boot(0.10, 0.10, 0.05))
    small = "\n".join(prereg_summary({"g": v}, {"g": 124}))
    assert "EXPLORATORY ONLY" in small and "Outcome" not in small and "H0" not in small
    full = "\n".join(prereg_summary({m: v for m in "abcd"}, {m: 1200 for m in "abcd"}))
    assert "Outcome: **H1 and H2 hold" in full


def test_costs_count_lost_margin():
    c = CostModel()
    free = c.term_cost({"free_returns": True}, 1.0) - c.term_cost({}, 1.0)
    assert free > 0.02  # extra returns lose the sale's margin, not only handling
    g = c.term_cost({"group_disc": 0.2}, 1.0)
    assert g > c.group_take * c.group_fill * 0.2  # unfilled groups lose orders too
