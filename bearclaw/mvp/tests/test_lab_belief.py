"""Step 7 of the lab: belief box and clarifying question."""

import asyncio
import copy
import json

import numpy as np
import pytest
import yaml

from bcmvp.core.llm import LLMClient, ModelSpec
from bcmvp.lab import belief, market
from bcmvp.lab.profile import load_profile
from bcmvp.lab.run import ROOT
from bcmvp.lab.scenario import generate

B2C = ROOT / "profiles" / "b2c_parcel_2026.yaml"


def test_posterior_is_bayes_on_seen_and_unseen_acts():
    pri = {("a", "hot"): 0.5, ("b", "hot"): 0.5}
    like = {("a", "hot"): {"x": 0.8, "y": 0.1}, ("b", "hot"): {"x": 0.2, "y": 0.5}}
    post = belief.posterior(pri, like, frozenset({"x"}))
    a, b = 0.5 * 0.8 * 0.9, 0.5 * 0.2 * 0.5                         # x seen, y not seen
    assert abs(post[("a", "hot")] - a / (a + b)) < 1e-12 and abs(sum(post.values()) - 1) < 1e-12
    assert belief.entropy({("a", "hot"): 1.0, ("b", "hot"): 0.0}) == 0.0 and abs(belief.entropy(pri) - 1.0) < 1e-12


def test_likelihood_is_learned_by_counting_and_hint_noise_blurs_it():
    p = load_profile(B2C)
    sensor = belief.KeywordSensor(p)
    assert sensor("I need it fast. I want to order today.") == frozenset({"speed", "today"})
    clear = belief.learn_likelihood(p, generate(p, 3000, seed=1, hint_noise=0.0), sensor)
    murky = belief.learn_likelihood(p, generate(p, 3000, seed=1, hint_noise=0.8), sensor)
    assert clear[("urgent", "hot")]["speed"] > 0.95 and clear[("price_hunter", "hot")]["speed"] < 0.05
    assert clear[("urgent", "hot")]["today"] > 0.95 and clear[("urgent", "cold")]["today"] < 0.05
    assert murky[("urgent", "hot")]["speed"] < 0.5 and murky[("price_hunter", "hot")]["speed"] > 0.05   # blurred
    assert murky[("urgent", "hot")]["speed"] > murky[("price_hunter", "hot")]["speed"]                  # but not erased
    sc = generate(p, 400, seed=2, hint_noise=0.8)
    hinted = [s.meta["hinted"] for s in sc]
    assert 0.32 < hinted.count("") / 400 < 0.48 and 0.32 < sum(h not in ("", s.buyer_type) for h, s in zip(hinted, sc)) / 400 < 0.48


def test_a_question_is_worthless_when_the_buyer_is_known_and_valuable_when_not():
    p = load_profile(B2C)
    c = market.Candidates(p)
    sensor = belief.KeywordSensor(p)
    like = belief.learn_likelihood(p, generate(p, 2000, seed=1, hint_noise=0.0), sensor)
    box = belief.BeliefBox(p, c, belief.truth_weights(p, c), like, ask_drop=0.03)
    sc = next(s for s in generate(p, 50, seed=3, presentation=market.PLAIN) if s.buyer_type == "risk_averse")
    ep = market.Episode(sc, sc.offers[0].letter)
    sure = box.advise(ep, sensor(sc.request))
    assert sure.question is None and max(sure.post.values()) > 0.99
    unsure = box.advise(ep, frozenset())                              # the request said nothing
    assert unsure.question is not None and unsure.voi > 0 and belief.entropy(unsure.post) > 1.5
    yes = box.after_answer(ep, frozenset(), "returns", True)
    before = unsure.post[("risk_averse", "hot")] + unsure.post[("risk_averse", "cold")]
    assert yes.post[("risk_averse", "hot")] + yes.post[("risk_averse", "cold")] > max(0.45, 1.5 * before)
    box.ask_drop = 0.5                                                # asking is too risky: offer now
    assert box.advise(ep, frozenset()).question is None


def test_highlight_points_at_a_benefit_the_buyer_did_not_mention():
    p = load_profile(B2C)
    c = market.Candidates(p)
    sensor = belief.KeywordSensor(p)
    like = belief.learn_likelihood(p, generate(p, 2000, seed=1), sensor)
    box = belief.BeliefBox(p, c, belief.truth_weights(p, c), like)
    for sc in generate(p, 30, seed=4, presentation=market.PLAIN):
        adv = box.advise(market.Episode(sc, sc.offers[0].letter), sensor(sc.request))
        if adv.highlight:
            a = p.attr(adv.highlight)
            assert c.offers[adv.offer][1][a.name] != a.base              # it is really in the offer
            if a.name == "delivery_days":
                assert "speed" not in sensor(sc.request)                 # and the buyer did not bring it up


def test_llm_sensor_only_labels_and_drops_unknown_acts(tmp_path):
    p = load_profile(B2C)
    spec = ModelSpec(name="sensor", provider="scripted")
    s = belief.LLMSensor(p, spec)
    msgs = s.prompt("Keep the cost down.")
    assert "price" in msgs[0]["content"] and "$" not in msgs[0]["content"] and msgs[1]["content"] == "Keep the cost down."

    async def go():
        client = LLMClient(tmp_path, scripted={"sensor": lambda m, c: json.dumps({"acts": ["price", "mood", "today"]})})
        try:
            return await s.label(client, "Keep the cost down.")
        finally:
            await client.aclose()

    assert asyncio.run(go()) == frozenset({"price", "today"})


def test_question_key_yes_is_rejected(tmp_path):
    raw = yaml.safe_load(B2C.read_text())
    bad = copy.deepcopy(raw)
    bad["questions"][0] = {"id": "speed", "text": "Fast?", True: {"urgent": 0.9}}      # what YAML makes of a bare `yes:`
    (tmp_path / "bad.yaml").write_text(yaml.safe_dump(bad))
    with pytest.raises(ValueError, match="p_yes"):
        load_profile(tmp_path / "bad.yaml")
