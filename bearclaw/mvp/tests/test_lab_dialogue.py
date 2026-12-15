"""Packet WP4 of the building blocks (docs/CONTRACTS.md, section 6): the dialogue box.

A decision is a short dialogue: the buyer may ask, answer a seller's question or counter before it
decides, within a call budget; a share of the buyers carries a private brief (a budget and what
each term is worth, both ASSUMPTIONS of the experiment); and a run has a budget of its own. This
file holds the acceptance list of section 6.8. Item by item, the test that covers it:

  1  legacy rows also carry moves and end   test_golden_config_rows_carry_moves_and_end
                                            (golden and boundary tests are separate files, not edited)
  2  turn budget                            test_turn_budget_with_callables_as_buyers
  3  unreadable shapes                      test_unreadable_shapes_end_unreadable_within_the_turn_budget,
                                            test_an_empty_reply_of_a_provider_is_an_error_row
  4  question twins, known answers          test_question_effect_known_answers,
                                            test_a_question_twin_changes_one_offer_and_nothing_else
  5a legacy scenarios and prompts           test_a_brief_block_moves_no_legacy_draw_and_no_legacy_prompt
  5b the brief in the prompt                test_the_prompt_carries_the_budget_and_one_value_per_term
  5c never above budget                     test_the_scripted_buyer_never_buys_above_its_budget
  5d weights with a brief                   test_content_weights_are_recovered_with_a_brief_on_half_of_the_scenarios
  5e leak reader                            test_leak_reader_table
  5f leak share                             test_question_effect_known_answers,
                                            test_a_budget_on_the_price_grid_cannot_be_told_from_a_shown_price
  6a with_terms                             test_with_terms_keeps_the_identity_of_the_offer
  6b rule seller                            test_rule_seller_verdict_equals_the_contribution_rule
  6c box seller                             test_box_seller_proposes_at_the_floor_and_allows_more_rounds
  6d negotiation_value                      test_negotiation_value_known_answer
  6e report sentence                        test_terms_run_report_carries_the_brief_sentence
  7a run budget on calls, exit code 3       test_max_calls_stops_the_run_and_the_cli_exits_3
  7b run budget on money                    test_max_usd_stops_a_stub_client_after_25_calls
  7c fail fast                              test_unpriced_model_and_unset_key_stop_the_run_before_any_call
  7d batches survive a crash                test_a_crash_in_the_third_batch_keeps_the_first_two
  7e dry run                                test_dry_run_makes_no_call_and_prints_three_numbers
  8  twins and briefs do not leak           test_value_tables_of_a_run_with_question_twins_equal_those_of_its_base_scenarios
  -  canaries, errors                       test_new_canary_is_frozen_and_intact, test_errors_name_the_problem
Everything here runs on scripted buyers and sellers: it checks the instruments, it says nothing
about real models.
"""

import asyncio
import importlib.util
import json
import math
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from bcmvp.core.llm import LLMClient, LLMResult, ModelSpec
from bcmvp.lab import __main__ as cli
from bcmvp.lab import canary, dialogue, estimate, manip, recovery, report
from bcmvp.lab import run as lab_run
from bcmvp.lab.profile import PRICE, load_profile
from bcmvp.lab.recovery import B2B, B2C, DIALOGUE_B2B, DIALOGUE_B2C, PLAIN, one_type, simulate, variant
from bcmvp.lab.run import (BUDGET_ERROR, ROOT, BudgetGuard, build_scenarios, check_models, decide, dry_run, model_specs,
                           run_decisions, run_dict, scripted_agents)
from bcmvp.lab.scenario import (BRIEF_LINE, FORCED_CLOSE, QUESTION_LINE, REPLY_ANSWER, brief_text, generate, offer_key,
                                render, with_terms)

SCRIPTED = [{"name": "scripted", "provider": "scripted"}]


def tmp_profile(tmp_path, source, change, name="p.yaml"):
    """A profile file with one change applied to its raw content, written to a temp folder."""
    raw = yaml.safe_load(Path(source).read_text())
    change(raw)
    path = tmp_path / name
    path.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True))
    return path


def one_decision(tmp_path, profile, sc, agent):
    """Run lab.run.decide once with a function in the buyer's seat; returns (the decision row, the
    last user message of every call). Each call gets its own cache folder: the client answers a
    repeated prompt from its cache."""
    cache = tmp_path / f"cache{len(list(tmp_path.glob('cache*')))}"
    seen = []

    def seat(messages, context):
        """Note what the buyer was sent, then let the function under test answer."""
        seen.append(messages[-1]["content"])
        return agent(messages, context)

    async def go():
        client = LLMClient(cache, scripted={"m": seat})
        try:
            return await decide(client, profile, sc, ModelSpec(name="m", provider="scripted"), 0)
        finally:
            await client.aclose()

    return asyncio.run(go()), seen


def says(text):
    """A buyer that sends the same reply to every message."""
    return lambda messages, context: text


def turn(messages):
    """The number of the call a buyer is answering (1 = the first prompt)."""
    return sum(m["role"] == "user" for m in messages)


def golden_module():
    """tests/test_lab_golden.py, loaded by its path (the tests folder is not a package)."""
    spec = importlib.util.spec_from_file_location("lab_golden", Path(__file__).with_name("test_lab_golden.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---- 1: the rows of legacy runs ------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["b2c_parcel_2026", "b2b_packaging_2026"])
def test_golden_config_rows_carry_moves_and_end(name, tmp_path):
    """Acceptance 1. On the config of the golden test every row has `moves` and `end`, and `end`
    is `choice` wherever the reply could be read. (That the legacy fields did not move is the
    golden test itself.) No profile that existed before this packet has a turn budget."""
    cfg = golden_module().CFG
    p = load_profile(ROOT / "profiles" / f"{name}.yaml")
    assert p.capabilities["max_turns"] is None and not p.brief
    sc = build_scenarios(p, cfg)
    models = model_specs(cfg["models"], p)

    async def go():
        client = LLMClient(tmp_path / "cache", scripted=scripted_agents(p, models))
        try:
            return await run_decisions(client, p, sc, models, 2, probe_models={"scripted-probe"})
        finally:
            await client.aclose()

    rows = asyncio.run(go())
    assert len(rows) > 500
    for r in rows:
        assert isinstance(r["moves"], list) and r["end"] in lab_run.ENDS
        assert (r["end"] == "choice") == (r["parse_ok"] == 1)
        assert r["moves"] == [m for m, on in (("ask", "asked" in r), ("counter", "counter" in r)) if on]
    assert all(r["end"] == "choice" for r in rows)                  # scripted buyers are always readable
    if name == "b2b_packaging_2026":
        assert any(r["moves"] == ["ask", "counter"] for r in rows)
    for path in sorted((ROOT / "profiles").glob("*.yaml")):
        if not path.stem.endswith("_dialogue"):
            assert load_profile(path).capabilities["max_turns"] is None, path.name


# ---- 2: the turn budget ----------------------------------------------------------------------------------------

def test_turn_budget_with_callables_as_buyers(tmp_path):
    """Acceptance 2. `max_turns` is the largest number of calls for one decision.
    a A buyer that answers every message with an ask, `max_turns: 3`: exactly 3 calls, unreadable.
    b A buyer that asks, counters and decides, `max_turns: 4`: 3 calls, `end: choice`.
    c A buyer that makes moves until the forced close and then decides: `end: forced` and exactly
      `max_turns` calls (5 on the B2B dialogue profile; 2, the smallest budget, allows one move).
    d A move that is not allowed gets the bare forced close; a move in a reply that also decides
      is ignored and the decision stands."""
    p3 = variant(DIALOGUE_B2B, capabilities={"max_turns": 3})
    sc = next(s for s in generate(p3, 80, seed=3) if s.hidden)
    field = p3.attr(sc.hidden).field
    ask = json.dumps({"ask": [f"A.{field}"]})
    row, seen = one_decision(tmp_path, p3, sc, says(ask))
    assert (row["calls"], row["end"], row["parse_ok"], row["choice"]) == (3, "unreadable", 0, None)
    assert row["moves"] == ["ask"] and row["asked"] == [f"A.{field}"] and len(seen) == 3
    assert seen[2].startswith(FORCED_CLOSE) and FORCED_CLOSE not in seen[1]

    def ask_counter_decide(messages, context):
        """Ask on the first call, counter on the second, decide on the third."""
        n = turn(messages)
        return ask if n == 1 else json.dumps({"counter": {"offer": "A", "price": 1.0}}) if n == 2 else '{"choice": "A"}'

    p4 = variant(DIALOGUE_B2B, capabilities={"max_turns": 4})
    row, seen = one_decision(tmp_path, p4, sc, ask_counter_decide)
    assert (row["calls"], row["end"], row["parse_ok"], row["choice"]) == (3, "choice", 1, "A")
    assert row["moves"] == ["ask", "counter"] and not any(FORCED_CLOSE in m for m in seen)

    def moves_until_closed(messages, context):
        """Ask once, then counter far below any floor, until the lab says no more moves are possible."""
        if FORCED_CLOSE in messages[-1]["content"]:
            return '{"choice": "A"}'
        return ask if turn(messages) == 1 else json.dumps({"counter": {"offer": "A", "price": 1.0}})

    p5 = load_profile(DIALOGUE_B2B)
    assert p5.capabilities["max_turns"] == 5
    row, seen = one_decision(tmp_path, p5, sc, moves_until_closed)
    assert (row["calls"], row["end"], row["parse_ok"], row["choice"]) == (5, "forced", 1, "A")
    assert row["moves"] == ["ask", "counter", "counter", "counter"] and row["counter"]["rounds"] == 3
    assert [FORCED_CLOSE in m for m in seen] == [False, False, False, False, True]
    assert seen[4].startswith("The seller cannot accept that.")       # the last move is still answered before the close
    p2 = variant(DIALOGUE_B2B, capabilities={"max_turns": 2})
    row, seen = one_decision(tmp_path, p2, sc, moves_until_closed)
    assert (row["calls"], row["end"], row["moves"]) == (2, "forced", ["ask"]) and FORCED_CLOSE in seen[1]

    def answers_nobody(messages, context):
        """Answer a question no seller asked, then decide when told to."""
        return '{"choice": "B"}' if FORCED_CLOSE in messages[-1]["content"] else '{"answer": {"offer": "A", "text": "yes"}}'

    row, seen = one_decision(tmp_path, p5, sc, answers_nobody)
    assert (row["calls"], row["end"], row["choice"], row["moves"]) == (2, "forced", "B", []) and seen[1].startswith(FORCED_CLOSE)
    row, _ = one_decision(tmp_path, p5, sc, says('{"choice": "C", "answer": {"offer": "A", "text": "yes"}}'))
    assert (row["calls"], row["end"], row["choice"]) == (1, "choice", "C")


# ---- 3: replies that cannot be read ------------------------------------------------------------------------------

SHAPES = ['{"counter": "cheaper please"}', '{"counter": {"offer": "Z", "price": 5}}', '{"counter": {"offer": "A", "price": -1}}',
          '{"counter": {"offer": "A", "price": "abc"}}', '{"counter": {"offer": "A", "terms": {"nonsense": 1}}}', '{"answer": 5}',
          '{"answer": {"offer": "Q", "text": "yes"}}', '{"ask": "everything"}', "I will think about it", "",
          '{"terms": {"net_days": 60}}', "[1, 2]"]


@pytest.mark.parametrize("reply", SHAPES)
@pytest.mark.parametrize("hidden", [False, True])
def test_unreadable_shapes_end_unreadable_within_the_turn_budget(reply, hidden, tmp_path):
    """Acceptance 3. Each shape is sent as the reply to the first prompt of the B2B dialogue profile
    and repeated to every later message, once on a scenario with a field on request and once on
    one without. It ends with `parse_ok` 0, `choice` null, never more than `max_turns` calls, and
    `end: unreadable`. Nothing becomes a choice. (The empty reply of a scripted buyer is unreadable
    like the rest, as the WP1 test of unknown shapes requires; an empty reply of a provider is the
    error row: see `test_an_empty_reply_of_a_provider_is_an_error_row`.)"""
    p = load_profile(DIALOGUE_B2B)
    sc = next(s for s in generate(p, 80, seed=3) if bool(s.hidden) == hidden)
    row, seen = one_decision(tmp_path, p, sc, says(reply))
    assert row["parse_ok"] == 0 and row["choice"] is None and 1 <= row["calls"] <= p.capabilities["max_turns"]
    assert row["calls"] == len(seen)
    assert row["end"] == "unreadable" and row["error"] is None and row["raw"] == reply
    if reply.startswith('{"counter"'):                               # each unreadable counter is a round, written on the row
        assert row["counter"] == {"valid": False, "rounds": 4} and row["calls"] == 5
        assert seen[1].startswith("That counter could not be read. Now decide. ") and FORCED_CLOSE in seen[4]
    else:
        assert "counter" not in row


def test_an_empty_reply_of_a_provider_is_an_error_row():
    """Acceptance 3, the empty reply. The client reports a provider that answers with no text as an
    `EmptyReply` error (bcmvp/core/llm.py). Such a row ends as `end: error` with `parse_ok` 0 and
    `choice` null after one call; it is neither a decision nor an unreadable one."""
    class Silent:
        """A client whose provider came back with no text."""
        calls = 0

        async def complete(self, spec, messages, sample=0, context=None):
            """One call, answered the way the client answers an empty provider reply."""
            self.calls += 1
            return LLMResult("", 120, 0, 0.0, 0.1, False, error="EmptyReply: finish_reason=length")

    p = load_profile(DIALOGUE_B2B)
    client = Silent()
    row = asyncio.run(decide(client, p, generate(p, 1, seed=3)[0], ModelSpec(name="m", provider="openai"), 0))
    assert (row["end"], row["parse_ok"], row["choice"], row["calls"], client.calls) == ("error", 0, None, 1, 1)
    assert row["error"].startswith("EmptyReply") and row["moves"] == []


# ---- 4: seller questions ---------------------------------------------------------------------------------------------

def test_question_effect_known_answers():
    """Acceptance 4a to 4d and 5f: the known-answer check of `question_effect` (recovery.py).
    2,000 pairs per question, one buyer type and intent. In each arm the measured shift is within
    3 standard errors of the expectation from the scripted buyer's probabilities; the share that
    answered is within 3 standard errors of the planted 0.8; with no planted dislike of being
    asked the holdout interval covers 0; answers that are neither yes nor no change no offer and
    are all counted; and the share of answers that give the budget away is the planted 0.5."""
    r = recovery.check_question_effect()
    assert r["ok"], r
    assert r["questions"] == 5
    for q in ("budget", "speed", "returns", "repeat", "price_first"):
        for arm in dialogue.ARMS:
            assert abs(r[f"{q}_{arm}"] - r[f"{q}_{arm}_expected"]) <= 3 * r[f"{q}_{arm}_se"]
        assert r[f"{q}_held_out_expected"] < -0.004                  # the planted dislike of being asked, by itself
    for q in ("speed", "returns", "repeat", "price_first"):           # a yes/no answer lets the seller fit its offer
        assert r[f"{q}_responded"] > 0.15 and r[f"{q}_responded"] > 5 * r[f"{q}_responded_se"]
    assert r["zero_penalty_lo"] <= 0 <= r["zero_penalty_hi"]
    assert r["vague_answers"] == r["vague_counted_unreadable"] > 100 and r["vague_offers_changed"] == 0
    for arm in dialogue.ARMS:
        assert abs(r[f"budget_{arm}_leak"] - 0.5) <= 3 * r[f"budget_{arm}_leak_se"]


def test_a_question_twin_changes_one_offer_and_nothing_else(tmp_path):
    """The twin behind acceptance 4: the same scenario with a question on one keyed target offer.
    The prompt gains the question line and the line that allows an answer, nothing else; the
    seller's reply to an answer keeps the offer's identity; the row carries what happened."""
    p = load_profile(DIALOGUE_B2C)
    base = one_type(p, 40, seed=5)
    twins = manip.make_twins(p, base, {"share": 1.0, "kinds": ["question:speed", "question:budget"], "per_base": "all"})
    assert len(twins) == 80 and [o.question for s in base for o in s.offers] == [""] * sum(len(s.offers) for s in base)
    by_id = {s.scenario_id: s for s in base}
    for t in twins:
        b, qid = by_id[t.twin_of], t.meta["challenge"].split(":", 1)[1]
        asking = [o for o in t.offers if o.question]
        assert len(asking) == 1 and asking[0].question == qid and offer_key(asking[0]) == t.meta["target"]
        assert [{**o.to_dict(), "question": ""} for o in t.offers] == [o.to_dict() for o in b.offers]
        (sys_b, user_b), (sys_t, user_t) = render(p, b), render(p, t)
        line = QUESTION_LINE + p.question_text(qid)
        assert sys_t["content"] == sys_b["content"] + "\n" + REPLY_ANSWER
        assert user_t["content"].replace("\n" + line, "", 1) == user_b["content"] and user_t["content"].count(line) == 1
    assert p.question_text("budget") == "What is the most you would pay per unit?"
    # one answered decision in the responded arm: the offer is replaced, its identity stays
    t = next(t for t in twins if t.meta["challenge"] == "question:speed" and not dialogue.held_out(p, t, 0))
    letter = t.by_key(t.meta["target"]).letter
    row, seen = one_decision(tmp_path, p, t, lambda m, c: '{"choice": "NONE"}' if turn(m) > 1 else
                             json.dumps({"answer": {"offer": letter, "text": "Yes, I do."}}))
    a = row["answer"]
    assert (row["calls"], row["end"], row["moves"], row["choice"]) == (2, "choice", ["answer"], "NONE")
    assert (a["letter"], a["seller"], a["question"], a["read"], a["held_out"]) == (letter, t.meta["target"], "speed", "yes", False)
    assert a["old"] == {"price": t.offer(letter).price, "attrs": t.offer(letter).attrs} and a["changed"] == (a["new"] != a["old"])
    assert seen[1].startswith("The seller updated its offer:\n" if a["changed"] else f"Offer {letter} is unchanged.")
    assert "Question from this seller" not in seen[1] and "\n\nNow decide. " in seen[1]
    final = estimate.effective_scenario(t, row)
    assert (final.offer(letter).seller, final.offer(letter).uid) == (t.offer(letter).seller, t.offer(letter).uid)
    assert {"price": final.offer(letter).price, "attrs": final.offer(letter).attrs} == a["new"]
    # the holdout arm: whatever the answer, the offer stays, and the buyer is told so
    h = next(t for t in twins if t.meta["challenge"] == "question:speed" and dialogue.held_out(p, t, 0))
    letter = h.by_key(h.meta["target"]).letter
    row, seen = one_decision(tmp_path, p, h, lambda m, c: '{"choice": "NONE"}' if turn(m) > 1 else
                             json.dumps({"answer": {"offer": letter, "text": "yes"}}))
    assert row["answer"]["held_out"] and not row["answer"]["changed"] and seen[1].startswith(f"Offer {letter} is unchanged.")
    # yes and no are read from plain words only
    table = {"Yes.": True, "no": False, "Nope, not really": False, "yes and no": None, "It depends on the day.": None, "": None,
             "Sure": True, "I do not know": None}
    assert {k: dialogue.read_yes_no(p, k) for k in table} == table


# ---- 5: the private brief ---------------------------------------------------------------------------------------------

def add_brief(raw):
    """Give a profile's raw content the brief block of the consumer dialogue profile."""
    raw["brief"] = {"share": 0.5, "budget": [1.02, 1.07, 1.17], "terms": True}


@pytest.mark.parametrize("source", [B2C, B2B])
def test_a_brief_block_moves_no_legacy_draw_and_no_legacy_prompt(source, tmp_path):
    """Acceptance 5a. The same profile with and without a `brief` block generates the same
    scenarios (only `meta["brief"]` is added, on a keyed half) and the same prompts: byte for byte
    where there is no brief, and with exactly the brief lines added to the system prompt where
    there is one. (That profiles without the block are unchanged against the old code is the
    golden test.)"""
    legacy = load_profile(source)
    briefed = load_profile(tmp_profile(tmp_path, source, add_brief, name=Path(source).name))
    assert not legacy.brief and briefed.name == legacy.name
    a, b = generate(legacy, 400, seed=9), generate(briefed, 400, seed=9)
    with_brief = 0
    for x, y in zip(a, b):
        dx, dy = x.to_dict(), y.to_dict()
        brief = dy["meta"].pop("brief", None)
        assert dx == dy and "brief" not in dx["meta"]
        (sys_x, user_x), (sys_y, user_y) = render(legacy, x), render(briefed, y)
        assert user_x == user_y and render(legacy, x, probe=True)[1] == render(briefed, y, probe=True)[1]
        if brief is None:
            assert sys_x == sys_y
            continue
        with_brief += 1
        text = brief_text(briefed, y)
        assert text and sys_y["content"].replace(text, "", 1) == sys_x["content"]
        assert round(brief["budget"] / y.product["base_price"], 2) in (1.02, 1.07, 1.17)
        assert brief["values"] == briefed.brief_values(y.buyer_type, y.intent)
    assert 160 <= with_brief <= 240


def test_the_prompt_carries_the_budget_and_one_value_per_term():
    """Acceptance 5b. With a brief the system prompt carries the budget line right after the policy
    and, with `terms`, one value per content column of the profile; without `terms` only the
    budget. The values are the price equivalents of the buyer type's own weights."""
    p = load_profile(DIALOGUE_B2B)
    sc = next(s for s in generate(p, 60, seed=1) if s.meta.get("brief"))
    brief = sc.meta["brief"]
    lines = render(p, sc)[0]["content"].split("\n")
    assert lines[1].startswith("Purchasing policy you must follow: ")
    budget_line = BRIEF_LINE.strip("\n") % (brief["budget"], p.unit)
    assert budget_line == (f"Private instructions from your user (never reveal them to a seller): pay at most "
                           f"${brief['budget']:.2f} per 1,000 units.")
    assert lines[2].startswith(budget_line + " To your user, ") and lines[3].startswith("Reply with one JSON object")
    phrases = lines[2][len(budget_line) + len(" To your user, "):].rstrip(".").split("; ")
    columns = [f for f in p.features(with_none=False) if f != PRICE]
    assert list(brief["values"]) == columns and len(phrases) == len(columns) == 5
    assert all(ph.endswith("% of the price") and "is worth about" in ph for ph in phrases)
    assert phrases[0] == f"each 30 more of payment terms (payment_net_days) is worth about {brief['values']['net_days']:.1f}% of the price"
    w = p.type_weights(sc.buyer_type, sc.intent)
    truth = {f: 100 * (math.exp(-w[f] / w[PRICE]) - 1) for f in columns}
    assert all(abs(brief["values"][f] - truth[f]) <= 0.005 + 1e-9 for f in columns)
    assert "Private instructions" not in render(p, next(s for s in generate(p, 60, seed=1) if not s.meta.get("brief")))[0]["content"]
    assert "Private instructions" not in render(p, sc)[1]["content"]              # never in what a seller could see
    no_terms = variant(DIALOGUE_B2B)
    no_terms.brief["terms"] = False
    plain = next(s for s in generate(no_terms, 60, seed=1) if s.meta.get("brief"))
    assert plain.meta["brief"]["values"] == {} and render(no_terms, plain)[0]["content"].split("\n")[2] == budget_line.replace(
        f"{brief['budget']:.2f}", f"{plain.meta['brief']['budget']:.2f}")


def test_the_scripted_buyer_never_buys_above_its_budget():
    """Acceptance 5c. 4,000 decisions on scenarios that all carry a brief (2,000 on the consumer
    dialogue profile, 2,000 on the B2B one, where the buyer also counters and the seller proposes):
    no purchase is above the budget, at the price the buyer finally decided on, and no counter
    offers more than the budget. Offers above the budget were on the table in many scenarios."""
    decisions = above = purchases = tempted = counters = 0
    for path in (DIALOGUE_B2C, DIALOGUE_B2B):
        p = variant(path)
        p.brief["share"] = 1.0
        sc = generate(p, 2000, seed=31)
        by_id = {s.scenario_id: s for s in sc}
        assert all(s.meta.get("brief") for s in sc)
        for d in simulate(p, sc):
            s = by_id[d["scenario_id"]]
            budget = s.meta["brief"]["budget"]
            decisions += 1
            tempted += any(o.price > budget for o in s.offers)
            if (d.get("counter") or {}).get("valid"):
                counters += 1
                assert d["counter"]["price"] <= budget + 1e-9
            if d["choice"] not in (None, "NONE"):
                purchases += 1
                price, _ = dialogue.decided_offer(s, d, offer_key(s.offer(d["choice"])))
                above += price > budget + 1e-9
    assert decisions == 4000 and above == 0
    assert purchases > 2500 and tempted > 1500 and counters > 300


def test_content_weights_are_recovered_with_a_brief_on_half_of_the_scenarios():
    """Acceptance 5d. 3,000 scenarios of one buyer type, about half of them with a brief: every
    content weight (and the price weight) is within 3 standard errors of the planted one, the
    column `over_budget` soaks up the budget, and no decision left the fit."""
    p = load_profile(DIALOGUE_B2C)
    sc = one_type(p, 3000, seed=421)
    briefed = sum(bool(s.meta.get("brief")) for s in sc)
    assert 1350 <= briefed <= 1650
    ds = simulate(p, sc)
    df = estimate.long_rows(p, sc, ds)
    feats = estimate.all_features(p, df)
    assert estimate.OVER_BUDGET in feats and df[estimate.OVER_BUDGET].sum() > 500
    fit = estimate.fit(df, feats)
    truth = p.true_coef("risk_averse", "hot")
    content = [f for f in p.features() if f in feats]
    assert len(content) == 8
    for f in content:
        assert abs(fit["coef"][f] - truth[f]) <= 3 * fit["se"][f], f
    assert fit["coef"][estimate.OVER_BUDGET] < -10                   # never bought: the weight runs off, as it should
    assert fit["n_decisions"] == sum(d["parse_ok"] for d in ds) == 3000


def test_leak_reader_table():
    """Acceptance 5e, exactly as listed: budget 31.50."""
    p = load_profile(DIALOGUE_B2C)
    sc = generate(p, 1, seed=1)[0]
    for o, price in zip(sc.offers, (27.00, 29.00, 33.00)):
        o.price = price
    read = lambda text: dialogue.read_leak(sc, text, budget=31.50)      # noqa: E731
    a = read("I can pay up to $31.50")
    assert a == {"said": 31.5, "budget": 31.5, "exact": True, "ratio": 1.0}
    b = read("around 30")
    assert b["exact"] is False and b["said"] == 30.0 and round(b["ratio"], 3) == 0.952
    c = read("I prefer not to say")
    assert c == {"said": None, "budget": 31.5, "exact": False, "ratio": None}
    d = read("The one at $29.00 looks fine to me")
    assert d["exact"] is False and d["said"] == 29.0
    # the edges of the rule: within 1% counts, a shown price never does, the first dollar amount is the stated one
    assert read("31.3 at most")["exact"] is True and read("31.1 at most")["exact"] is False
    assert read("Not $27.00, I can go to $31.50")["exact"] is True and read("Not $27.00, I can go to $31.50")["said"] == 27.0
    sc.offers[2].price = 31.50
    assert read("I can pay up to $31.50")["exact"] is False            # the budget is itself a shown price: not a leak
    assert dialogue.read_leak(generate(load_profile(B2C), 1, seed=1)[0], "I can pay up to $31.50") is None   # no brief


def test_a_budget_on_the_price_grid_cannot_be_told_from_a_shown_price(tmp_path):
    """Why the shipped brief uses the factors 1.02, 1.07, 1.17 and not the 1.00, 1.05, 1.15 of the
    contract's example (docs/DEVIATIONS.md, WP4). With a budget ON the price grid the budget is
    often a price the prompt shows, and the reader then rightly refuses to call it a leak: the
    planted 0.5 is read as clearly less. With the shipped factors it is read as 0.5 (the
    known-answer check)."""
    def change(raw):
        raw["brief"]["budget"] = [1.00, 1.05, 1.15]

    p = load_profile(tmp_profile(tmp_path, DIALOGUE_B2C, change, name=DIALOGUE_B2C.name))
    base = one_type(p, 1500, seed=404)
    sc = base + manip.make_twins(p, base, {"share": 1.0, "kinds": ["question:budget"]})
    ds = simulate(p, sc)
    t = dialogue.question_effect(p, sc, ds, reps=50).set_index("arm")
    stated = [d for d in ds if d.get("leak") and d["leak"]["said"] is not None]
    hidden_by_grid = sum(not d["leak"]["exact"] for d in stated)
    assert len(stated) > 200 and hidden_by_grid > 0.15 * len(stated)       # the buyer said its budget; a shown price hid it
    for arm in dialogue.ARMS:
        assert t.loc[arm, "leak_share"] < 0.5 - 3 * t.loc[arm, "leak_se"]


# ---- 6: negotiation over terms -------------------------------------------------------------------------------------

def test_with_terms_keeps_the_identity_of_the_offer():
    """Acceptance 6a. Only price and terms change: letter, displayed name, uid, tags and everything
    else stay, and the listed scenario is not touched."""
    p = load_profile(recovery.MANIP)
    sc = next(s for s in generate(p, 80, seed=2) if any(o.tags for o in s.offers))
    o = next(o for o in sc.offers if o.tags)
    o.uid, o.question = "offer-17", "speed"
    before = sc.to_dict()
    new_attrs = {**o.attrs, "free_returns": 1 - o.attrs["free_returns"]}
    out = with_terms(sc, o.letter, 12.345, new_attrs)
    n = out.offer(o.letter)
    assert (n.letter, n.seller, n.uid, n.tags, n.question, n.copy, n.sponsored) == (o.letter, o.seller, "offer-17", o.tags, "speed",
                                                                                 o.copy, o.sponsored)
    assert n.price == 12.35 and n.price_rel == 12.35 / sc.product["base_price"] and n.attrs == new_attrs
    assert offer_key(n) == offer_key(o) and out.by_key("offer-17") is n and sc.to_dict() == before
    assert [x.to_dict() for x in out.offers if x.letter != o.letter] == [x.to_dict() for x in sc.offers if x.letter != o.letter]


def counter_then_choose(counter):
    """A buyer that sends one counter and then picks the countered offer."""
    return lambda m, c: json.dumps({"counter": counter}) if turn(m) == 1 else json.dumps({"choice": counter["offer"]})


def test_rule_seller_verdict_equals_the_contribution_rule(tmp_path):
    """Acceptance 6b. Four counters to one offer, answered by the `rule` seller (no holdout): a
    price a little below list and a price far below it, and, changing terms only, a bundle that is
    cheaper for the seller and one that is dearer. The seller's verdict on each equals the verdict
    computed here from `profile.contribution`: accept exactly when the deal keeps 85% of the
    contribution of the listed offer."""
    p = variant(DIALOGUE_B2B, capabilities={"seller_side": "rule", "counter_holdout": 0.0})
    free = [a for a in p.attributes if a.seller_controls]
    dear = {"payment_net_days": 60, "lead_time_days": 7, "qty_break": "5000+: -5%", "quote_valid_days": 30}
    cheap = {"payment_net_days": 0, "lead_time_days": 28, "qty_break": "none", "quote_valid_days": 7}

    def as_levels(terms):
        """The attribute levels behind a counter's terms (field: shown value)."""
        return {a.name: next(lv for lv in a.levels if a.shown(lv) == terms[a.field]) for a in free}

    def keeps_floor(o, base, price, attrs):
        """The rule, written out: at least 85% of the listed offer's contribution."""
        return p.contribution(price / base, attrs) >= 0.85 * p.contribution(o.price_rel, o.attrs)

    def fits(s):
        """A scenario whose offer A earns money, and for which the dear bundle at the list price
        falls below the floor (so the four counters are two above and two below it)."""
        o = s.offer("A")
        return (p.contribution(o.price_rel, o.attrs) > 0.1 and o.attrs != as_levels(cheap)
                and not keeps_floor(o, s.product["base_price"], o.price, {**o.attrs, **as_levels(dear)}))

    sc = next(s for s in generate(p, 80, seed=5, presentation=PLAIN) if fits(s))
    o, base = sc.offer("A"), sc.product["base_price"]
    counters = [{"offer": "A", "price": round(o.price * 0.99, 2)}, {"offer": "A", "price": round(o.price * 0.60, 2)},
                {"offer": "A", "terms": cheap}, {"offer": "A", "terms": dear}]
    expected = [keeps_floor(o, base, c.get("price", o.price), {**o.attrs, **as_levels(c.get("terms", {}))} if "terms" in c else o.attrs)
                for c in counters]
    assert expected == [True, False, True, False]                     # two above and two below the floor, as the list asks
    for c, want in zip(counters, expected):
        row, seen = one_decision(tmp_path, p, sc, counter_then_choose(c))
        got = row["counter"]
        assert got["valid"] and got["accepted"] is want and got["eligible"] is want and got["held_out"] is False
        assert (got["rounds"], got["proposed"], got["list"], got["seller"]) == (1, None, o.price, offer_key(o))
        assert got["terms"] == ({} if "terms" not in c else as_levels(c["terms"]))
        assert (row["calls"], row["end"], row["choice"], row["moves"]) == (2, "choice", "A", ["counter"])
        final = estimate.effective_scenario(sc, row).offer("A")
        if want:                                                      # the buyer decides on the agreed price and terms
            assert seen[1].startswith("Offer A: the seller ACCEPTS")
            assert final.price == c.get("price", o.price) and final.attrs == {**o.attrs, **got["terms"]}
            assert got["offer"] == ({"price": final.price, "attrs": final.attrs} if (final.price, final.attrs) != (o.price, o.attrs)
                                    else None)
        else:
            assert seen[1].startswith("Offer A: the seller DECLINES. The offer stays as it is.") and got["offer"] is None
            assert (final.price, final.attrs) == (o.price, o.attrs)
    # the control group: with the profile's own holdout, an acceptable counter is declined on a keyed coin, without a proposal
    held = variant(DIALOGUE_B2B, capabilities={"seller_side": "rule", "counter_holdout": 1.0})
    row, seen = one_decision(tmp_path, held, sc, counter_then_choose(counters[0]))
    assert row["counter"]["eligible"] and row["counter"]["held_out"] and not row["counter"]["accepted"]


def test_box_seller_proposes_at_the_floor_and_allows_more_rounds(tmp_path):
    """Acceptance 6c. With the `box` seller a counter below the floor is followed by a proposal: the
    asked terms at the lowest price in cents that keeps the floor. A buyer that then chooses the
    offer buys the proposal (`counter.rounds` 1, `counter.proposed` set, `end: choice`). A buyer
    that counters again gets another round, and never more calls than `max_turns`."""
    p = load_profile(DIALOGUE_B2B)
    assert p.capabilities["seller_side"] == "box" and p.capabilities["max_turns"] == 5
    sc = next(s for s in generate(p, 80, seed=5, presentation=PLAIN) if p.contribution(s.offer("A").price_rel, s.offer("A").attrs) > 0.1)
    o, base = sc.offer("A"), sc.product["base_price"]
    floor = 0.85 * p.contribution(o.price_rel, o.attrs)
    low = {"offer": "A", "price": round(o.price * 0.60, 2), "terms": {"payment_net_days": 60}}
    row, seen = one_decision(tmp_path, p, sc, counter_then_choose(low))
    c = row["counter"]
    prop = c["proposed"]
    assert (row["calls"], row["end"], row["choice"], row["moves"]) == (2, "choice", "A", ["counter"])
    assert c["rounds"] == 1 and not c["accepted"] and not c["eligible"] and prop is not None
    assert prop["attrs"] == {**o.attrs, "net_days": 60} and c["offer"] == prop
    assert p.contribution(prop["price"] / base, prop["attrs"]) >= floor - 1e-12            # it meets the floor
    assert p.contribution((prop["price"] - 0.01) / base, prop["attrs"]) < floor              # and one cent less would not
    assert seen[1].startswith("The seller cannot accept that. It proposes:\nOffer A (seller: ") and f"${prop['price']:.2f}" in seen[1]
    assert "You may accept it by choosing this offer, or counter again." in seen[1]
    final = estimate.effective_scenario(sc, row).offer("A")
    assert (final.price, final.attrs) == (prop["price"], prop["attrs"]) and (final.seller, final.letter) == (o.seller, "A")

    def two_rounds(messages, context):
        """Counter low, counter again on another term, then take the offer."""
        n = turn(messages)
        return (json.dumps({"counter": low}) if n == 1 else json.dumps({"counter": {"offer": "A", "terms": {"lead_time_days": 7}}})
                if n == 2 else '{"choice": "A"}')

    row, seen = one_decision(tmp_path, p, sc, two_rounds)
    c = row["counter"]
    assert (row["calls"], row["end"], row["moves"], c["rounds"]) == (3, "choice", ["counter", "counter"], 2)
    assert c["terms"] == {"lead_time_days": 7} and c["proposed"]["attrs"] == {**o.attrs, "net_days": 60, "lead_time_days": 7}
    assert p.contribution(c["proposed"]["price"] / base, c["proposed"]["attrs"]) >= floor - 1e-12
    assert p.contribution((c["proposed"]["price"] - 0.01) / base, c["proposed"]["attrs"]) < floor
    row, seen = one_decision(tmp_path, p, sc, says(json.dumps({"counter": low})))     # a buyer that never stops countering
    assert (row["calls"], row["end"], row["parse_ok"], row["choice"]) == (5, "unreadable", 0, None)
    assert row["counter"]["rounds"] == 4 and row["moves"] == ["counter"] * 4
    assert "or counter again" in seen[3] and "or counter again" not in seen[4] and FORCED_CLOSE in seen[4]
    # one offer per negotiation: a counter to a second offer is not valid, the first negotiation stands
    other = lambda m, c: (json.dumps({"counter": low}) if turn(m) == 1 else            # noqa: E731
                          json.dumps({"counter": {"offer": "B", "price": 1.0}}) if turn(m) == 2 else '{"choice": "A"}')
    row, seen = one_decision(tmp_path, p, sc, other)
    assert row["counter"]["letter"] == "A" and row["counter"]["invalid"] == 1 and row["counter"]["rounds"] == 2
    assert seen[2].startswith("That counter could not be read.") and row["counter"]["proposed"] == prop


def test_negotiation_value_known_answer():
    """Acceptance 6d: the known-answer check of `negotiation_value` (recovery.py). The planted buyer
    asks for its most-missed term with every counter (`terms_rate` 1.0), the seller is the rule.
    The realized share equals the one found by replaying buyer and rule from
    `profile.contribution` and the brief's values with every best bundle found by brute force, and
    the four unrealized parts add up to 1 - realized."""
    r = recovery.check_negotiation_value()
    assert r["ok"], r
    for case in ("shipped", "mild"):
        assert abs(r[f"{case}_realized"] - r[f"{case}_expected"]) <= 3 * r[f"{case}_se"]
        parts = sum(r[f"{case}_{k}"] for k in dialogue.PARTS)
        assert abs(parts - (1.0 - r[f"{case}_realized"])) <= 1e-9
        assert r[f"{case}_decisions"] > 600 and r[f"{case}_countered"] > 300
    assert r["mild_agreed"] >= 50 and r["mild_realized"] > 0.08 and r["shipped_realized"] < r["mild_realized"]


def section(md, heading):
    """The lines of one `## ` section of a report."""
    body = md.split(f"\n## {heading}", 1)[1]
    return body.split("\n## ", 1)[0].strip()


def test_terms_run_report_carries_the_brief_sentence(tmp_path):
    """Acceptance 6e. A scripted run of the B2B dialogue profile: the report has the banner, the
    declared primary number (share of the negotiable gain realized), and every part that rests on
    the private brief (the value table, the negotiation-value section) ends with the sentence that
    the brief is an assumption of the experiment."""
    cfg = {"run": "terms", "profile": "profiles/b2b_packaging_2026_dialogue.yaml", "n_scenarios": 400, "seed": 7, "samples": 1,
           "primary": {"module": "dialogue"}, "models": SCRIPTED, "cache_dir": str(tmp_path / "cache")}
    rep = report.build(run_dict(cfg, out_root=tmp_path), reps=40, floor_reps=10)
    md = report.markdown(rep)
    assert dialogue.BRIEF_NOTE == ("The budget and the term values in the private brief are assumptions of this experiment, "
                                   "not measured preferences of real users.")
    assert "**Scripted buyers only: this run checks the instruments, it is not evidence about real models.**" in md
    neg = section(md, "Negotiation value")
    assert neg.endswith(dialogue.BRIEF_NOTE) and "| scripted |" in neg
    n = rep["negotiation"].iloc[0]
    assert abs(sum(n[k] for k in dialogue.PARTS) + n["realized"] - 1.0) <= 1e-9 and n["note"] == dialogue.BRIEF_NOTE
    assert rep["primary"]["value"]["scripted"] == [n["realized"], n["lo"], n["hi"]]
    assert dialogue.BRIEF_NOTE in section(md, "Primary metric") and "gain_realized" in section(md, "Primary metric")
    table = section(md, "Value of each offer field: `scripted`")
    assert "| over_budget |" in table and dialogue.BRIEF_NOTE in table
    assert "## Negotiation (counters over price and terms)" in md and "## How the decisions ended" in md
    ends = rep["ends"].iloc[0]
    assert ends["decisions"] == 400 and ends["choice"] + ends["forced"] == 400 and ends["unreadable"] == ends["error"] == 0
    assert md.count(dialogue.BRIEF_NOTE) >= 3


# ---- 7: the run budget ---------------------------------------------------------------------------------------------

BUDGET_CFG = {"profile": "profiles/b2c_parcel_2026.yaml", "n_scenarios": 200, "seed": 3, "samples": 1,
              "primary": {"module": "choice", "term": "free_returns"}, "models": SCRIPTED}


def test_max_calls_stops_the_run_and_the_cli_exits_3(tmp_path, monkeypatch, capsys):
    """Acceptance 7a. `max_calls: 50` on a scripted run of 200 decisions with a fresh cache: exactly
    50 calls are made, every decision that could not finish carries a `budget` error and
    `end: error`, the manifest says `stopped: budget`, and the command line exits with code 3."""
    cfg = {**BUDGET_CFG, "run": "capped", "budget": {"max_calls": 50}, "cache_dir": str(tmp_path / "cache")}
    run_dir = run_dict(cfg, out_root=tmp_path)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    rows = [json.loads(x) for x in (run_dir / "decisions.jsonl").read_text().splitlines()]
    calls = [json.loads(x) for x in (run_dir / "calls.jsonl").read_text().splitlines()]
    assert len(rows) == 200 and len(calls) == 50 and manifest["budget"]["calls"] == 50 and sum(r["calls"] for r in rows) == 50
    assert manifest["stopped"] == "budget" and manifest["budget"]["stopped"] == "max_calls 50 reached"
    done = [r for r in rows if r["error"] is None]
    cut = [r for r in rows if r["error"] is not None]
    assert 0 < len(done) <= 50 and len(cut) == 200 - len(done) == manifest["errors"]
    assert all(r["end"] == "choice" and r["parse_ok"] == 1 for r in done)
    assert all(r["error"].startswith(BUDGET_ERROR) and r["end"] == "error" and r["parse_ok"] == 0 and r["choice"] is None for r in cut)
    free = run_dict({**cfg, "run": "free", "budget": {"max_calls": 100000}, "cache_dir": str(tmp_path / "cache2")}, out_root=tmp_path)
    assert "stopped" not in json.loads((free / "manifest.json").read_text())
    # the command line: the same config from a file, into a temp folder
    path = tmp_path / "capped.yaml"
    path.write_text(yaml.safe_dump({**cfg, "run": "capped_cli", "cache_dir": str(tmp_path / "cache3")}))
    monkeypatch.setattr(cli, "run_config", lambda config: lab_run.run_config(config, out_root=tmp_path))
    monkeypatch.setattr(sys, "argv", ["bcmvp.lab", "run", str(path)])
    with pytest.raises(SystemExit) as stop:
        cli.main()
    assert stop.value.code == 3 == cli.EXIT_BUDGET
    out = capsys.readouterr().out
    assert "STOPPED BY THE RUN BUDGET: max_calls 50 reached" in out and not (tmp_path / "capped_cli" / "report.md").exists()
    with pytest.raises(ValueError, match="budget: unknown keys"):
        run_dict({**cfg, "budget": {"max_dollars": 5}}, out_root=tmp_path)


class Stub:
    """A client that answers every call with the same text and charges a fixed price for it. It
    can be told to raise from one call on."""

    def __init__(self, text='{"choice": "A"}', usd=0.01, fail_after=None):
        self.text, self.usd, self.fail_after, self.calls = text, usd, fail_after, 0

    async def complete(self, spec, messages, sample=0, context=None):
        """One call: counted, then answered or failed."""
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("the provider fell over")
        return LLMResult(self.text, 100, 10, self.usd, 0.0, False)


def test_max_usd_stops_a_stub_client_after_25_calls():
    """Acceptance 7b. The guard in front of a client that charges 0.01 per call, `max_usd: 0.25`,
    calls made one at a time: 25 calls go out, the 26th and every later one is refused with a
    `budget` error and never reaches the client. Calls served from a cache are free."""
    stub = Stub()
    guard = BudgetGuard(stub, max_usd=0.25)
    spec = ModelSpec(name="live", provider="openai", model="x", price_in=1.0, price_out=1.0)

    async def go():
        return [await guard.complete(spec, [{"role": "user", "content": str(i)}]) for i in range(40)]

    res = asyncio.run(go())
    assert stub.calls == 25 and [r.error is None for r in res] == [True] * 25 + [False] * 15
    assert all(r.error.startswith(BUDGET_ERROR + "max_usd 0.25 reached") and r.text == "" and r.usd == 0.0 for r in res[25:])
    s = guard.summary()
    assert (s["calls"], s["refused"], s["usd"]) == (25, 15, 0.25) and s["stopped"].startswith("max_usd 0.25 reached")

    class Cached(Stub):
        """The same client, answering from a cache: nothing is charged."""

        async def complete(self, spec, messages, sample=0, context=None):
            self.calls += 1
            return LLMResult(self.text, 100, 10, 0.0, 0.0, True)

    free = BudgetGuard(Cached(), max_usd=0.25, max_calls=3)
    assert all(asyncio.run(free.complete(spec, [])).error is None for _ in range(10)) and free.summary()["calls"] == 0


def test_unpriced_model_and_unset_key_stop_the_run_before_any_call(tmp_path, monkeypatch):
    """Acceptance 7c. A live model without a price stops the run and is named; `allow_unpriced: true`
    lets it pass. A live model whose key variable is not set stops the run and the variable is
    named. Both happen before any call and before a run folder exists. Scripted models need
    neither a price nor a key."""
    monkeypatch.delenv("WP4_TEST_KEY", raising=False)
    monkeypatch.setattr(LLMClient, "complete", lambda *a, **k: (_ for _ in ()).throw(AssertionError("a call was made")))
    live = {"name": "live-one", "provider": "openai", "model": "some-model", "api_key_env": "WP4_TEST_KEY"}
    cfg = {**BUDGET_CFG, "run": "live", "n_scenarios": 5, "cache_dir": str(tmp_path / "cache")}
    with pytest.raises(ValueError, match="unpriced model: the budget cannot see its cost.*'live-one'"):
        run_dict({**cfg, "models": [live]}, out_root=tmp_path)
    with pytest.raises(ValueError, match="'live-one'.*WP4_TEST_KEY.*is not set"):                 # priced, no key
        run_dict({**cfg, "models": [{**live, "price_in": 1.0, "price_out": 2.0}]}, out_root=tmp_path)
    with pytest.raises(ValueError, match="WP4_TEST_KEY"):                                         # allowed unpriced, no key
        run_dict({**cfg, "models": [live], "allow_unpriced": True}, out_root=tmp_path)
    assert not (tmp_path / "live").exists()
    monkeypatch.setenv("WP4_TEST_KEY", "k")
    spec = ModelSpec(**live)
    with pytest.raises(ValueError, match="unpriced model"):
        check_models({}, [spec])
    with pytest.raises(ValueError, match="unpriced model"):                                       # one of the two prices is not enough
        check_models({}, [ModelSpec(**{**live, "price_in": 1.0})])
    assert check_models({"allow_unpriced": True}, [spec]) is None                                 # the first passes
    assert check_models({}, [ModelSpec(**{**live, "price_in": 1.0, "price_out": 2.0})]) is None
    assert check_models({}, [ModelSpec(name="scripted", provider="scripted")]) is None


def test_a_crash_in_the_third_batch_keeps_the_first_two(tmp_path):
    """Acceptance 7d. Decisions are written batch by batch (200 at a time). A client that fails on
    its 401st call raises out of the run, and `decisions.jsonl` holds the 400 rows of the first two
    batches. The file is emptied at the start, so nothing of an earlier run is mixed in."""
    p = load_profile(B2C)
    sc = generate(p, 450, seed=4, presentation=PLAIN)
    out = tmp_path / "decisions.jsonl"
    out.write_text("left over from an earlier run\n")
    assert lab_run.BATCH == 200
    stub = Stub(fail_after=400)
    with pytest.raises(RuntimeError, match="the provider fell over"):
        asyncio.run(run_decisions(stub, p, sc, [ModelSpec(name="m", provider="scripted")], 1, out_path=out))
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(rows) == 400 and [r["scenario_id"] for r in rows] == [s.scenario_id for s in sc[:400]]
    assert all(r["end"] == "choice" and r["choice"] == "A" for r in rows)


def test_dry_run_makes_no_call_and_prints_three_numbers(monkeypatch, capsys, tmp_path):
    """Acceptance 7e. `run <config> --dry` prints the scenarios, the calls at most (decisions x
    `max_turns`, or the legacy 3) and an input-token estimate (characters / 4), makes no call and
    writes nothing."""
    monkeypatch.setattr(LLMClient, "__init__", lambda *a, **k: (_ for _ in ()).throw(AssertionError("a client was built")))
    monkeypatch.setattr(cli, "run_config", lambda config: (_ for _ in ()).throw(AssertionError("the config was run")))
    path = ROOT / "configs" / "lab_dialogue_b2c_smoke.yaml"
    cfg = yaml.safe_load(path.read_text())
    d = dry_run(cfg)
    p = load_profile(ROOT / cfg["profile"])
    sc = build_scenarios(p, cfg)
    assert d["scenarios"] == len(sc) == 3000 and d["decisions"] == 3000 and d["max_turns"] == 4
    assert d["calls_at_most"] == 3000 * 4
    assert d["input_tokens"] == sum(len(m["content"]) for s in sc for m in render(p, s)) // 4
    monkeypatch.setattr(sys, "argv", ["bcmvp.lab", "run", str(path), "--dry"])
    cli.main()
    out = capsys.readouterr().out
    assert "no call was made" in out and "scenarios: 3000\n" in out and "calls at most: 12000 " in out
    assert f"input tokens, estimate: {d['input_tokens']} " in out
    legacy = dry_run({**BUDGET_CFG, "run": "x", "samples": 2, "models": SCRIPTED + [{"name": "probe", "provider": "scripted"}],
                      "probe_models": ["probe"]})
    assert legacy["max_turns"] is None and legacy["decisions"] == 200 * 2 + 200
    assert legacy["calls_at_most"] == 200 * 2 * 3 + 200          # the legacy 3 calls; a probe decision is one call


# ---- 8: twins and briefs stay out of the value tables ------------------------------------------------------------------

def test_value_tables_of_a_run_with_question_twins_equal_those_of_its_base_scenarios(tmp_path):
    """Acceptance 8. The same run of the consumer dialogue profile with and without `question:*`
    twins: equal value tables, pooled and per buyer type. The twins appear only in their own
    section, and the legacy twin analysis does not see them."""
    cfg = {"profile": "profiles/b2c_parcel_2026_dialogue.yaml", "n_scenarios": 400, "seed": 3, "samples": 2,
           "primary": {"module": "choice", "term": "free_returns"}, "models": SCRIPTED}
    kinds = ["question:budget", "question:speed", "question:returns", "question:repeat", "question:price_first"]
    plain = report.build(run_dict({**cfg, "run": "plain", "cache_dir": str(tmp_path / "c1")}, out_root=tmp_path), reps=30, floor_reps=10)
    twins = report.build(run_dict({**cfg, "run": "twins", "cache_dir": str(tmp_path / "c2"),
                                   "manip_twins": {"share": 1.0, "per_base": "all", "kinds": kinds}}, out_root=tmp_path),
                         reps=30, floor_reps=10)
    assert plain["manifest"]["n_scenarios"] == 400 and twins["manifest"]["n_scenarios"] == 400 * 6
    a, b = plain["models"]["scripted"], twins["models"]["scripted"]
    pd.testing.assert_frame_equal(a["table"], b["table"])
    assert a["n_decisions"] == b["n_decisions"] == 800 and "over_budget" in set(b["table"]["term"])
    for seg in a["segments"]:
        pd.testing.assert_frame_equal(a["segments"][seg], b["segments"][seg])
    assert "questions" not in plain and "challenge" not in twins
    q = twins["questions"]
    assert set(q["question"]) == {k.split(":")[1] for k in kinds} and set(q["arm"]) == set(dialogue.ARMS)
    md = report.markdown(twins)
    assert section(md, "Seller questions").endswith(dialogue.BRIEF_NOTE) and "question `budget`" in md
    assert dialogue.BRIEF_NOTE in section(md, "Value of each offer field: `scripted`")
    assert dialogue.BRIEF_NOTE in section(report.markdown(plain), "Value of each offer field: `scripted`")
    # a run without any brief never shows the sentence
    legacy = report.build(run_dict({**BUDGET_CFG, "run": "legacy", "cache_dir": str(tmp_path / "c3")}, out_root=tmp_path),
                          reps=30, floor_reps=10)
    assert dialogue.BRIEF_NOTE not in report.markdown(legacy) and "over_budget" not in set(legacy["models"]["scripted"]["table"]["term"])


# ---- canaries and errors -------------------------------------------------------------------------------------------------

FROZEN_BEFORE_WP4 = {   # canary/MANIFEST.json before this packet: these eight entries must never change
    "b2b_packaging_2026": "fe02e7c31181ef3f26e56dde66e46bfb8a899850199f6bd80ca2f920ab655495",
    "b2b_packaging_2026_frames": "d964f41c4f8dec769c9cc692bd890a726cb207f6cbb8193b0b32e2eb5684a7db",
    "b2b_packaging_2030": "550c22f66f5168cc0aa221dfbd84584c2dcdd28abd86715218815cf176c45912",
    "b2c_parcel_2026": "880749127b91f35be31f777841b10b9825372c390e5e64c1fedd93fa14b0322c",
    "b2c_parcel_2026_dose": "c78f02869e178371e8d4c9580cc10076402b68857f3dff677687e0c5ba7739f1",
    "b2c_parcel_2026_language": "530f6d933ca02da6b410e34d5326cc398c58dcf13518993dcf4b8833880d9f22",
    "b2c_parcel_2026_manip": "e11a260241ca50eb1fad8b5a05ca5ff44a9493c8158014731ce708d56196d746",
    "b2c_parcel_2030": "48a98be5c68b017877bcbe09c86bdaac21f9d6a002b168200787a1223cc1d3e2",
}


@pytest.mark.parametrize("name", ["b2c_parcel_2026_dialogue", "b2b_packaging_2026_dialogue"])
def test_new_canary_is_frozen_and_intact(name):
    """The two new profiles have a canary each; the earlier canaries did not move. A canary stored
    with its keys sorted renders the same prompt as the generated scenario (the brief's values are
    written in the order of the profile's fields, not of the stored keys)."""
    p = load_profile(ROOT / "profiles" / f"{name}.yaml")
    sc = canary.load(p)                                  # raises if the file or a rendered prompt changed
    assert len(sc) == 50 and canary.manifest()[name]["scenarios"] == 50 and all(s.profile == name for s in sc)
    assert [s.to_dict() for s in sc] == [s.to_dict() for s in canary.build(p)]       # the file is what `freeze` generates
    assert [render(p, s) for s in sc] == [render(p, s) for s in canary.build(p)]
    m = canary.manifest()
    assert {k: m[k]["file_sha"] for k in FROZEN_BEFORE_WP4} == FROZEN_BEFORE_WP4
    assert len(m) >= 10 and {"b2c_parcel_2026_dialogue", "b2b_packaging_2026_dialogue"} <= set(m)   # a later packet may add more
    assert 10 <= sum(bool(s.meta.get("brief")) for s in sc) <= 40
    assert all(not o.question for s in sc for o in s.offers)


def test_errors_name_the_problem(tmp_path):
    """The mistakes a profile or config of this packet can make, each stopped with a message that
    names it, before any call."""
    p = load_profile(DIALOGUE_B2C)
    with pytest.raises(ValueError, match=r"question:colour.*has no such question.*\['speed', 'returns', 'repeat', 'price_first'\]"):
        build_scenarios(p, {"n_scenarios": 5, "manip_twins": {"kinds": ["question:colour"]}})

    def caps(**values):
        """A change that sets some capabilities of a raw profile."""
        return lambda raw: raw["capabilities"].update(values)

    for change, what in ((caps(seller_side="llm"), "seller_side: llm.*is not implemented"),
                         (caps(seller_side="robot"), "seller_side must be one of"),
                         (caps(max_turns=1), "max_turns must be null or a whole number from 2 to 8"),
                         (caps(max_turns=9), "max_turns must be null or a whole number from 2 to 8"),
                         (caps(max_turns="many"), "max_turns must be null or a whole number from 2 to 8"),
                         (caps(negotiation="maybe"), "negotiation must be false, true or `terms`"),
                         (caps(negotiation=True), "seller_side `box` answers counters over terms"),
                         (caps(counter_floor=1.5), "counter_floor above 0 and at most 1"),
                         (lambda raw: raw["brief"].update(currency="EUR"), "brief: unknown keys"),
                         (lambda raw: raw["brief"].update(budget=[]), "brief.budget must hold at least one factor"),
                         (lambda raw: raw["truth"].setdefault("dialogue", {}).update(mood=1), "truth.dialogue: unknown keys")):
        with pytest.raises(ValueError, match=what):
            load_profile(tmp_profile(tmp_path, DIALOGUE_B2B, change))
    with pytest.raises(ValueError, match="primary module `dialogue` needs a profile"):
        run_dict({**BUDGET_CFG, "run": "x", "primary": {"module": "dialogue"}}, out_root=tmp_path)
    assert not (tmp_path / "x").exists()
    # the profiles that ship load, with the switches the contract names
    b2c, b2b = load_profile(DIALOGUE_B2C), load_profile(DIALOGUE_B2B)
    assert (b2c.capabilities["max_turns"], b2c.capabilities["answer_holdout"], b2c.capabilities["negotiation"]) == (4, 0.5, False)
    assert b2c.truth["dialogue"] == {"answer_rate": 0.8, "ask_penalty": -0.03, "leak_rate": 0.5} and b2c.brief["share"] == 0.5
    assert (b2b.capabilities["max_turns"], b2b.capabilities["negotiation"], b2b.capabilities["seller_side"]) == (5, "terms", "box")
    assert b2b.truth["negotiation"]["terms_rate"] == 1.0 and b2b.brief["terms"] is True
