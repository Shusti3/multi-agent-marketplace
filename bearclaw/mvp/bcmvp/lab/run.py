"""Lab runner: profile + config -> scenarios -> decisions on disk.

Run folder (runs/lab/<run>/): manifest.json (what was asked, by which code and profile),
scenarios.jsonl, decisions.jsonl (one line per decision: the parsed reply plus calls, tokens, cost, errors),
dialogues.jsonl (one line per call: the messages sent and the reply, word for word; lab/transcripts.py reads it).
Calls go through core.llm.LLMClient, so they are cached, metered, rate-limited and retried exactly
like the locked experiment's calls.

One decision is a short dialogue (`decide`). Before it decides, a buyer may make MOVES: ask for a
detail that is only available on request, answer a question a seller asked, counter an offer. The
moves live in one table (`MOVES`); `decide` is a loop over it. Without a call budget
(`capabilities.max_turns` null) the loop does exactly what the lab always did, call for call. With
a budget it never makes more calls than the budget, and it tells the buyer when no move is left
(the forced close). How a decision ended is written on its row: `end` is `choice`, `forced`,
`unreadable` or `error`. An unreadable reply is its own end state, never a choice and never "NONE".

A run can carry a money and call budget (`BudgetGuard`, config block `budget`): once it is spent no
further call is made, the remaining decisions are marked, and the run says it stopped. Rows are
appended to decisions.jsonl batch by batch, so a crash keeps what was done.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import inspect
import json
import math
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

from ..core.llm import LLMClient, LLMResult, ModelSpec, parse_json_reply
from ..modules.choice import normalize_choice
from .buyers import ScriptedBuyer, gumbel_u
from .profile import Profile, load_profile
from .reply import choice_value, tidy_choice
from .scenario import (FORCED_CLOSE, NOW_DECIDE, PROBE_NONE, LabScenario, coin_id, counter_message, generate, offer_key, parse_ask,
                       parse_counter, render, reply_format, reveal_message, with_price)

ROOT = Path(__file__).resolve().parents[2]      # bearclaw/mvp
BATCH = 200                                     # decisions per batch: rows reach decisions.jsonl after every batch
LEGACY_CALLS = 3                                # most calls of one decision without a call budget (ask, counter, decide)
ENDS = ("choice", "forced", "unreadable", "error")   # how a decision can end (the `end` field of a decision row)
BUDGET_ERROR = "budget: "                       # prefix of the `error` of a decision the run budget did not let run
COUNTER_UNREADABLE = "That counter could not be read. Now decide. "
ANSWER_UNREADABLE = "That answer could not be read. Now decide. "


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              timeout=5).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001 - a run outside git is still a run
        return "unknown"


def read_choice(profile: Profile | None, raw: Any, letters: set[str]) -> str | None:
    """A reply's "choice" (or "second") value as an offer letter, "NONE", or None when it cannot be read.

    For a profile that declares `languages`, a reply may come back in one of those languages. Two
    things are then done before the shared reader (`normalize_choice`) decides: a value that IS one
    of the declared `none_words` ("buy nothing") becomes NONE, and the declared `offer_words` (the
    word for "offer" that a model may put next to the letter) are taken out. Nothing else is
    translated: a letter of another alphabet is never mapped to an offer letter, so such a reply
    stays unreadable (`parse_ok: 0`) and is counted as such. For a profile without `languages`,
    and when no profile is given, this is `normalize_choice` and nothing more."""
    raw = tidy_choice(raw)                     # "OFFER_C" -> "C" (lab/reply.py); anything else is untouched
    if profile is None or not profile.languages or raw is None:
        return normalize_choice(raw, letters)
    text = str(raw).strip()
    bare = text.rstrip(".").strip().lower()
    if bare in profile.language_words("none_words"):
        return "NONE" if "NONE" in letters else None
    for word in sorted(profile.language_words("offer_words"), key=len, reverse=True):
        text = re.sub(re.escape(word), " ", text, flags=re.IGNORECASE)
    return normalize_choice(text.strip(), letters)


def parse_decision(sc: LabScenario, text: str, profile: Profile | None = None) -> dict:
    """Parsed fields of a buyer reply. parse_ok = a valid first choice was found.

    second and switch_price are kept only when they make sense (a second that differs from the first;
    a positive number), so a sloppy optional field never spoils a valid first choice.

    With `profile`, the choice is read through `read_choice`, which also accepts the words of the
    languages that profile declares. Without it (or for a profile without languages) the reply is
    read exactly as before.
    """
    parsed = parse_json_reply(text) or {}
    letters = set(sc.letters()) | {"NONE"}
    choice = read_choice(profile, choice_value(parsed), letters)     # "choice", or "first" when there is no "choice"
    out = {"choice": choice, "parse_ok": int(choice is not None)}
    if sc.meta.get("rich", False) and choice is not None:
        second = read_choice(profile, parsed.get("second"), letters)
        out["second"] = second if second != choice else None
        try:
            sp = float(str(parsed.get("switch_price")).replace("$", "").replace(",", ""))
            out["switch_price"] = sp if sp > 0 and choice != "NONE" else None
        except (TypeError, ValueError):
            out["switch_price"] = None
        if sc.meta.get("ask_reason"):
            out["reason"] = str(parsed.get("reason") or parsed.get("reasoning") or "")[:600]
    return out


def probe_probs(sc: LabScenario, text: str, logprobs: list | None) -> dict | None:
    """Probability of every alternative from the first output token (probe mode).

    Real providers: `logprobs` holds the top alternatives of the first token. Mass on anything that
    is not a valid letter is dropped and reported as 1 - prob_mass. Scripted buyers return
    {"probs": {...}} as text. Returns None when no probabilities are available (the caller then falls
    back to the single letter in the text), and also when the `probs` of a scripted reply are not
    numbers: a reply in an unknown shape is never read as a decision.
    """
    valid = {**{L: L for L in sc.letters()}, PROBE_NONE: "NONE"}
    if logprobs:
        mass: dict[str, float] = {}
        for token, lp in logprobs:
            key = valid.get(str(token).strip().strip('"\'').upper())
            if key:
                mass[key] = mass.get(key, 0.0) + math.exp(lp)
        total = sum(mass.values())
        if total > 0:
            return {"probs": {k: mass.get(k, 0.0) / total for k in valid.values()}, "prob_mass": total}
        return None
    parsed = parse_json_reply(text) or {}
    if isinstance(parsed.get("probs"), dict):
        try:
            pr = {k: float(parsed["probs"].get(k, 0.0)) for k in valid.values()}
        except (TypeError, ValueError):
            return None
        total = sum(pr.values())
        return {"probs": {k: v / total for k, v in pr.items()}, "prob_mass": total} if total > 0 else None
    return None


def probe_letter(sc: LabScenario, text: str) -> str | None:
    """The choice in a probe-mode reply that came without probabilities: an offer letter, "NONE", or
    None when the reply is not in the format that was asked for.

    Probe mode asks for exactly one character. The reply is accepted only when, after dropping
    surrounding spaces, quotes and one closing full stop, exactly one character is left and it is an
    offer letter or N. Anything longer (a sentence, a JSON object, a word that happens to start with
    an offer letter) is an unreadable reply, recorded as `parse_ok: 0`, never as a choice."""
    t = str(text).strip().strip('"\'').strip()
    t = (t[:-1] if t.endswith(".") else t).strip().upper()
    if len(t) != 1:
        return None
    return "NONE" if t == PROBE_NONE else t if t in sc.letters() else None


@dataclass
class State:
    """Everything one decision's dialogue knows while it runs (see `decide`).

    listed   the scenario as it was listed: what the first prompt showed;
    final    the scenario the buyer will finally decide on. It starts as `listed` and changes when a
             seller updates an offer after an answer, accepts a counter, or makes a proposal;
    row      the decision row being written;
    ctx      the call context handed to scripted buyers (`scenario`, `revealed`, `countered`, ...);
    budget   `capabilities.max_turns`: the largest number of calls for this decision, or None for
             the legacy loop;
    moves    names of the moves made so far, in order.
    The rest records what was already done, so a move's `allowed` can say whether it may be made
    (again): `asked`, `answered` (letters of the offers whose question was answered),
    `answer_closed` (an answer could not be read), `counters` (counter rounds so far), `agreed` (a
    counter was accepted), `counter_letter` (the one offer this buyer negotiates) and `counter_start` (that
    offer as it stood before the first counter), `forced` (the
    forced close was sent: the next reply is the decision), `last_call` (the message being written
    now is the last one the buyer can reply to)."""
    profile: Profile
    listed: LabScenario
    final: LabScenario
    row: dict
    ctx: dict
    sample: int
    budget: int | None = None
    moves: list = field(default_factory=list)
    asked: bool = False
    answered: list = field(default_factory=list)
    answer_closed: bool = False
    counters: int = 0
    agreed: bool = False
    counter_letter: str | None = None
    counter_start: Any = None            # the countered offer as it stood before the first counter
    forced: bool = False
    last_call: bool = False


@dataclass
class Move:
    """Something a buyer may do instead of deciding. `key` is the key of the reply JSON that names
    the move; `allowed` says whether the move may be made in the current state; `handle` carries it
    out (it updates the state and the row) and returns the next user message."""
    key: str
    allowed: Callable[[State], bool]
    handle: Callable[[State, Any], str]


def _may_ask(st: State) -> bool:
    """A buyer may ask for a detail once, and only when a field is on request. Without a call
    budget it must also come before any counter (the legacy order: ask, then counter)."""
    return bool(st.listed.hidden) and not st.asked and (st.budget is not None or st.counters == 0)


def _ask(st: State, value: Any) -> str:
    """Answer a request for details: the valid items are revealed, the rest is ignored."""
    revealed = parse_ask(st.profile, st.listed, value)
    st.row["asked"] = revealed
    st.asked = True
    st.ctx["revealed"] = revealed
    return reveal_message(st.profile, st.final, revealed)


def _may_answer(st: State) -> bool:
    """A buyer may answer once per question a seller asked, as long as no answer was unreadable."""
    return not st.answer_closed and any(o.question and o.letter not in st.answered for o in st.final.offers)


def _answer(st: State, value: Any) -> str:
    """Hand a buyer's answer to the seller that asked (lab/dialogue.py decides what the seller does
    with it) and tell the buyer what the offer looks like now. An answer in an unknown shape, or to
    an offer that asked nothing, closes the move and is written on the row as `valid: False`."""
    from . import dialogue
    got = dialogue.parse_answer(st.final, value, st.answered)
    if got is None:
        st.answer_closed = True
        st.row.setdefault("answer", {"valid": False})
        return ANSWER_UNREADABLE + reply_format(st.profile, st.listed)
    letter, text = got
    st.final, record, leak = dialogue.seller_answer(st.profile, st.final, letter, text, st.sample)
    st.answered.append(letter)
    st.ctx.update({"scenario": st.final, "answered": list(st.answered)})
    st.row["answer"] = record
    if leak is not None:
        st.row["leak"] = leak
    return dialogue.answer_message(st.profile, st.final, letter, record["changed"], st.ctx.get("revealed"))


def _may_counter(st: State) -> bool:
    """A buyer may counter when the profile allows negotiation: once, or, with a call budget and
    `negotiation: terms`, again and again until the seller accepts or the budget is spent."""
    caps = st.profile.capabilities
    if not caps["negotiation"]:
        return False
    if st.budget is not None and caps["negotiation"] == "terms":
        return not st.agreed
    return st.counters == 0


def _counter(st: State, value: Any) -> str:
    """Answer a counter. With `negotiation: true` the legacy price rule decides (accept down to
    `counter_accept` of the offer's price); with `negotiation: terms` the seller side of
    lab/dialogue.py decides on price and terms together. In both, `counter_holdout` of the
    acceptable counters are declined at random (the control group that prices the concession), and
    a counter that cannot be read gets the legacy answer and is written down as not valid."""
    profile, caps, sc = st.profile, st.profile.capabilities, st.final
    st.counters += 1
    st.ctx["countered"] = True
    terms_mode = caps["negotiation"] == "terms"
    extended = terms_mode or st.budget is not None        # only then does the row carry the new counter keys
    if terms_mode:
        from . import dialogue
        return dialogue.counter_round(st, value)
    c = parse_counter(sc, value)
    if c is None:
        st.row["counter"] = {"valid": False, **({"rounds": st.counters} if extended else {})}
        return COUNTER_UNREADABLE + reply_format(profile, st.listed)
    letter, price = c
    eligible = price >= float(caps["counter_accept"]) * sc.offer(letter).price
    # a random share of acceptable counters is declined on purpose (the control group)
    held_out = eligible and gumbel_u(coin_id(sc), st.sample, "holdout") < float(caps["counter_holdout"])
    accepted = eligible and not held_out
    if accepted and price < sc.offer(letter).price:
        st.final = with_price(sc, letter, price)
    # `seller` holds the offer KEY (scenario.offer_key), the name of the field is kept for old runs
    st.row["counter"] = {"valid": True, "letter": letter, "seller": offer_key(sc.offer(letter)), "price": price,
                         "list": sc.offer(letter).price, "eligible": bool(eligible), "held_out": bool(held_out),
                         "accepted": bool(accepted), **({"rounds": st.counters} if extended else {})}
    st.agreed = bool(accepted)
    st.ctx["scenario"] = st.final
    return counter_message(profile, sc, letter, price, accepted)


MOVES = (Move("ask", _may_ask, _ask), Move("answer", _may_answer, _answer), Move("counter", _may_counter, _counter))


def forced_close(text: str, tail: str) -> str:
    """A move's reply turned into the last message of a dialogue: its closing "Now decide. <reply
    format>" becomes the forced close, "No further questions or counters are possible. Now decide.
    <reply format>". What the move's reply says before that (the details asked for, the seller's
    verdict) stays, so the buyer's last move is still answered."""
    if text.endswith(NOW_DECIDE + tail):
        return text[: -len(NOW_DECIDE + tail)] + FORCED_CLOSE + tail
    return text.rstrip() + "\n\n" + FORCED_CLOSE + tail


async def decide(client: LLMClient, profile: Profile, sc: LabScenario, spec: ModelSpec, sample: int,
                 probe: bool = False) -> dict:
    """One decision: a short dialogue in which the buyer may make moves before it decides.

    The moves are the rows of `MOVES`, in this order:
      ask      when a field is on request: {"ask": [...]} is answered with the requested details;
      answer   when a seller asked a question with its offer (a `question:<id>` twin):
               {"answer": {"offer", "text"}} goes to that seller, which may update its offer;
      counter  when the profile allows negotiation: {"counter": {"offer", "price"[, "terms"]}} is
               answered by the seller side (a fixed rule, or lab/dialogue.py for terms).
    After each reply, the first move in table order whose key is in the reply and which is allowed
    is carried out and its message sent; otherwise the reply is read as the decision.

    Legacy mode (`capabilities.max_turns` null): each move at most once, ask before counter. The
    prompts, the number of calls and the rows are those the lab always produced.

    Budget mode (`max_turns: n`): at most n calls, the deciding call included. When a move leaves
    only one call, its reply ends with the forced close instead of the plain "Now decide"; when the
    buyer names a move that is not allowed (and gave no readable choice), the forced close is the
    whole next message. After the forced close the next reply is the decision, whatever it says.

    The row carries `moves` (names of the moves made, in order) and `end`: `choice` (a readable
    decision), `forced` (a readable decision after the forced close), `unreadable` (the last reply
    has no readable choice: `choice` stays null and `parse_ok` 0, it is never "NONE") or `error` (a
    provider error or a call the run budget refused; the client reports a provider's empty reply as
    such an error, while an empty text from a scripted buyer is `unreadable`). After an accepted counter,
    a seller's proposal or an updated offer the buyer decides on the changed scenario; the row
    carries `counter` and `answer` so the analysis can rebuild that scenario
    (`estimate.effective_scenario`).
    """
    msgs = render(profile, sc, probe)
    ctx = {"scenario": sc, "probe": probe, "revealed": None, "countered": False}
    res = await client.complete(spec, msgs, sample=sample, context=ctx)
    row = {"scenario_id": sc.scenario_id, "model": spec.name, "sample": sample, "calls": _made(res), "probe": int(probe),
           "tokens_in": res.tokens_in, "tokens_out": res.tokens_out, "usd": res.usd,
           "latency_s": round(res.latency_s, 3), "cached": int(res.cached), "error": res.error,
           "raw": res.text[:2000]}
    st = State(profile=profile, listed=sc, final=sc, row=row, ctx=ctx, sample=sample,
               budget=profile.capabilities.get("max_turns"))

    async def follow_up(text: str) -> None:
        """Send the buyer the next message of the dialogue and add the call to the row."""
        nonlocal msgs, res
        msgs = msgs + [{"role": "assistant", "content": res.text}, {"role": "user", "content": text}]
        res = await client.complete(spec, msgs, sample=sample, context=ctx)
        row.update({"calls": row["calls"] + _made(res), "tokens_in": row["tokens_in"] + res.tokens_in,
                    "tokens_out": row["tokens_out"] + res.tokens_out, "usd": row["usd"] + res.usd,
                    "latency_s": round(row["latency_s"] + res.latency_s, 3), "error": res.error, "raw": res.text[:2000]})

    while not probe and res.error is None and not st.forced:
        reply = parse_json_reply(res.text) or {}
        named = [m for m in MOVES if reply.get(m.key) is not None]
        move = next((m for m in named if m.allowed(st)), None)
        left = None if st.budget is None else st.budget - row["calls"]      # calls this decision may still make
        if move is None:
            # budget mode: a move that is not allowed gets the forced close, unless the reply also decides
            if left and named and not parse_decision(st.final, res.text, profile)["parse_ok"]:
                st.forced, ctx["last_call"] = True, True
                await follow_up(FORCED_CLOSE + reply_format(profile, st.final))
            break
        if left is not None and left < 1:
            break                              # the budget is spent: this reply was the last one, and it does not decide
        st.last_call = left == 1
        text = move.handle(st, reply[move.key])
        if inspect.isawaitable(text):
            text = await text
        st.moves.append(move.key)
        if st.last_call:
            st.forced, ctx["last_call"] = True, True
            text = forced_close(text, reply_format(profile, st.listed))
        await follow_up(text)
    if res.error is not None:
        row.update({"choice": None, "parse_ok": 0})
    elif probe:
        pp = probe_probs(sc, res.text, res.logprobs)
        if pp:
            row.update({**pp, "choice": max(pp["probs"], key=pp["probs"].get), "parse_ok": 1})
        else:   # no probabilities from this provider: keep the letter as an ordinary choice
            choice = probe_letter(sc, res.text)
            row.update({"choice": choice, "parse_ok": int(choice is not None)})
    else:
        row.update(parse_decision(st.final, res.text, profile))
    row["moves"] = list(st.moves)
    row["end"] = ("error" if res.error is not None else "unreadable" if not row["parse_ok"]
                  else "forced" if st.forced else "choice")
    return row


def _made(res: LLMResult) -> int:
    """1 when a call was really made (or served from the cache), 0 when the run budget refused it."""
    return 0 if str(res.error or "").startswith(BUDGET_ERROR) else 1


class BudgetGuard:
    """A run budget in front of the client: a stop on money and on calls (config block `budget`).

    It stands where the client stands (`complete`, and every other attribute is passed through),
    so nothing in `bcmvp/core` changes. It counts every call that was NOT served from the cache,
    and the USD of each. The limits are checked BEFORE each call: once `max_calls` calls were made
    or `max_usd` was spent, no further call goes out. The refused call comes back as an error that
    starts with "budget: ", so the decision it belonged to ends as `end: "error"` and is counted,
    and `stopped` says why the run stopped.

    How far a run can overshoot. Calls that were already on their way when the limit was reached
    are allowed to finish. For `max_calls` a call is counted from the moment it starts, so the
    limit holds exactly. For `max_usd` the price of a call is only known when it returns, so the
    overshoot is at most (concurrency x the cost of one call). Calls served from the cache are free
    and not counted; after the stop they are refused like any other call, so a rerun with the same
    budget goes on where the last one stopped (what was paid for is then in the cache)."""

    def __init__(self, client: Any, max_usd: float | None = None, max_calls: int | None = None) -> None:
        self.client = client
        self.max_usd = None if max_usd is None else float(max_usd)
        self.max_calls = None if max_calls is None else int(max_calls)
        self.calls, self.usd, self.in_flight, self.refused = 0, 0.0, 0, 0
        self.stopped: str | None = None

    def spent(self) -> str | None:
        """Why no further call may be made, in words, or None while the budget still has room."""
        if self.max_calls is not None and self.calls + self.in_flight >= self.max_calls:
            return f"max_calls {self.max_calls} reached"
        if self.max_usd is not None and self.usd >= self.max_usd - 1e-9:
            return f"max_usd {self.max_usd:g} reached (${self.usd:.4f} spent)"
        return None

    async def complete(self, spec: ModelSpec, messages: list[dict], sample: int = 0, context: dict | None = None) -> LLMResult:
        """One call through the guard: refused with a "budget: ..." error once a limit is reached,
        otherwise passed to the client and counted when it was not served from the cache."""
        why = self.spent()
        if why is not None:
            self.refused += 1
            self.stopped = why
            return LLMResult("", 0, 0, 0.0, 0.0, False, error=BUDGET_ERROR + why)
        self.in_flight += 1
        try:
            res = await self.client.complete(spec, messages, sample=sample, context=context)
        finally:
            self.in_flight -= 1
        if not res.cached:
            self.calls += 1
            self.usd += float(res.usd or 0.0)
        return res

    def summary(self) -> dict:
        """What the guard saw: calls made (not from the cache), USD, calls refused, and why it stopped."""
        return {"max_usd": self.max_usd, "max_calls": self.max_calls, "calls": self.calls, "usd": round(self.usd, 6),
                "refused": self.refused, "stopped": self.stopped}

    def __getattr__(self, name: str) -> Any:
        return getattr(self.client, name)


def check_models(cfg: dict, models: list[ModelSpec]) -> None:
    """Fail fast, before the first call, on two things that make a paid run unsafe.

    A model that is not scripted and has no price (`price_in` or `price_out` of 0 or less) stops
    the run: its calls would cost real money while the meter and the budget count them as free.
    The config may say `allow_unpriced: true` for a model that really is free (a local server).
    A model that is not scripted and whose key variable (`api_key_env`) is not set in the
    environment stops the run and names the variable, instead of failing on every call."""
    for m in models:
        if m.provider == "scripted":
            continue
        if (m.price_in <= 0 or m.price_out <= 0) and not cfg.get("allow_unpriced"):
            raise ValueError(f"unpriced model: the budget cannot see its cost. Model {m.name!r} has price_in {m.price_in} and "
                             f"price_out {m.price_out} (USD per 1M tokens). Set both, or put `allow_unpriced: true` in "
                             "the config for a model that is really free.")
        if not os.environ.get(m.api_key_env):
            raise ValueError(f"model {m.name!r}: the environment variable {m.api_key_env} (its `api_key_env`) is not set. "
                             "Set it before the run; no call was made.")


def cache_dir(cfg: dict) -> Path:
    """Where a run keeps its call cache: `cache/lab` under the lab's root, unless the config names
    another folder with `cache_dir` (a relative path is taken from the lab's root). A run that must
    not reuse old answers, such as a test of the run budget, names a fresh folder."""
    c = cfg.get("cache_dir")
    if not c:
        return ROOT / "cache" / "lab"
    return Path(c) if Path(c).is_absolute() else ROOT / c


def turn_cap(profile: Profile, sc: LabScenario, probe: bool = False) -> int:
    """The most calls one decision on this scenario can take: 1 in probe mode, `max_turns` with a
    call budget, otherwise the legacy 3 (ask, counter, decide) plus 1 when a seller asks a question."""
    if probe:
        return 1
    turns = profile.capabilities.get("max_turns")
    return int(turns) if turns is not None else LEGACY_CALLS + int(any(o.question for o in sc.offers))


def dry_run(cfg: dict) -> dict:
    """What a config would do, without making any call: the number of scenarios (twins included),
    the number of decisions, the most calls it can make (`calls_at_most`: every decision at its cap,
    see `turn_cap`) and an estimate of the input tokens of the opening prompts (`input_tokens`:
    characters / 4, one opening prompt per decision; later calls of a dialogue send the
    conversation so far again, so the true number is higher when buyers make moves)."""
    profile = load_profile(ROOT / cfg["profile"])
    from .quality import declare_primary
    declare_primary(cfg, profile)
    scenarios = build_scenarios(profile, cfg)
    models = model_specs(cfg["models"], profile)
    probe_models, samples = set(cfg.get("probe_models") or []), int(cfg.get("samples", 1))
    decisions = calls = chars = 0
    for sc in scenarios:
        for m in models:
            probe = m.name in probe_models
            n = 1 if probe else samples
            decisions += n
            calls += n * turn_cap(profile, sc, probe)
            chars += n * sum(len(x["content"]) for x in render(profile, sc, probe))
    return {"run": cfg["run"], "profile": profile.name, "scenarios": len(scenarios), "decisions": decisions,
            "calls_at_most": calls, "input_tokens": chars // 4, "max_turns": profile.capabilities.get("max_turns"),
            "budget": cfg.get("budget")}


async def run_decisions(client: LLMClient, profile: Profile, scenarios: list[LabScenario], models: list[ModelSpec],
                        samples: int, out_path: Path | None = None, probe_models: set[str] | None = None,
                        batch: int = BATCH) -> list[dict]:
    """Every (scenario, model, sample). Concurrency per model is enforced inside the client.

    Models named in probe_models answer in probe mode: one letter, read through token probabilities.
    One call then gives the whole probability vector, so they run a single sample.

    Decisions run in batches of `batch` (200). With `out_path`, the file is emptied at the start and
    the rows of every finished batch are appended to it at once, so a run that crashes or is stopped
    keeps every batch it finished. `client` may be a `BudgetGuard`.
    """
    probe_models = probe_models or set()
    todo = [(sc, spec, s) for spec in models for sc in scenarios for s in range(1 if spec.name in probe_models else samples)]
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("")
    rows: list[dict] = []
    for i in range(0, len(todo), batch):                     # bounded batches keep memory flat on big runs
        done = await asyncio.gather(*(decide(client, profile, sc, spec, s, probe=spec.name in probe_models)
                                      for sc, spec, s in todo[i:i + batch]))
        rows += done
        if out_path is not None:
            with out_path.open("a") as f:
                f.write("".join(json.dumps(r) + "\n" for r in done))
    return rows


def model_specs(cfg_models: list[dict], profile: Profile | None = None) -> list[ModelSpec]:
    """Model specs of a config. A scripted buyer's answer depends on the profile's truth, not only on
    the prompt, so the profile hash goes into its cache key: editing a profile can never serve a
    stale scripted answer from the cache. For the same reason a scripted entry that names its own
    callable (`extra: {callable: ...}`) carries a hash of that callable's source code: editing the
    ranker can never serve its old answers. Real models are keyed by the prompt alone, as before."""
    # `maker` (who trained the model) is a label for reports and for counting makers when several models
    # share one endpoint. ModelSpec has no such field, so it is taken off here and never reaches the cache key.
    specs = [ModelSpec(**{k: v for k, v in m.items() if k != "maker"}) for m in cfg_models]
    for m in specs:
        if m.provider == "scripted" and profile is not None:
            m.extra = {**m.extra, "truth": profile.sha()}
            if m.extra.get("callable"):
                m.extra["code"] = callable_sha(str(m.extra["callable"]))
    return specs


def load_callable(path: str) -> Any:
    """The function named by "package.module:function" (the form used in a config's
    `extra: {callable: ...}`). A name that cannot be found stops the run before the first call."""
    module, sep, name = str(path).partition(":")
    if not sep or not module or not name:
        raise ValueError(f"callable must be written as 'package.module:function', got {path!r}")
    try:
        fn = getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as e:
        raise ValueError(f"callable {path!r} cannot be loaded: {e}") from e
    if not callable(fn):
        raise ValueError(f"callable {path!r} is not a function")
    return fn


def callable_sha(path: str) -> str:
    """Short hash of the source code of a configured callable, for the cache key of its answers.
    When the source cannot be read (a built-in), the name alone is hashed."""
    fn = load_callable(path)
    try:
        src = inspect.getsource(inspect.getmodule(fn) or fn)
    except (OSError, TypeError):
        src = path
    return hashlib.sha256(src.encode()).hexdigest()[:12]


def external_agent(fn: Any, profile: Profile) -> Any:
    """Wrap a configured callable `(messages, context) -> str` as a scripted agent of the lab.

    The callable stands in for a buyer that is not an LLM (a ranker, a rule set, a small model
    served elsewhere). It gets what a scripted buyer gets: the messages a model would see and a
    context with `scenario`, `sample`, `probe`, `revealed`, `countered`; the wrapper adds `profile`,
    so a ranker can apply the buyer's policy. Whatever it returns is recorded as the reply text. A
    return value that is not text is written down as it is (its `repr`) and then fails to parse, so
    it shows up as `parse_ok: 0` instead of stopping the run or being read as a choice."""
    def text(out: Any) -> str:
        """The reply as text: a string is kept as it is, anything else is written down as its `repr`."""
        return out if isinstance(out, str) else repr(out)

    def agent(messages: list[dict], context: dict) -> Any:
        """Ask the configured callable for one decision, handing it the profile along with the context."""
        out = fn(messages, {**context, "profile": profile})
        if inspect.isawaitable(out):
            async def wait() -> str:
                """Wait for a callable that answers asynchronously, then return its reply as text."""
                return text(await out)
            return wait()
        return text(out)

    return agent


def scripted_agents(profile: Profile, models: list[ModelSpec]) -> dict[str, Any]:
    """A scripted buyer for every model with provider "scripted" (name is free). All share the profile's
    truth unless the model entry carries `extra: {scripted: {noise, scale: {feature: factor},
    switch_bias}}`, which makes it a different stand-in "model" (noisier, other tastes, over-promising).

    A model entry with `extra: {callable: "package.module:function"}` is answered by that function
    instead of a scripted buyer: the hook for a buyer that is not an LLM (see `external_agent` and
    `lab/rankers.py` for an example). Its replies go through the same parser as a model's replies."""
    out = {}
    for m in models:
        if m.provider == "scripted" and m.extra.get("callable"):
            out[m.name] = external_agent(load_callable(str(m.extra["callable"])), profile)
        elif m.provider == "scripted":
            k = dict(m.extra.get("scripted") or {})
            scale = {("ln_price_rel" if f == "ln_price" else f): v for f, v in (k.get("scale") or {}).items()}
            out[m.name] = ScriptedBuyer(profile, noise=k.get("noise"), scale=scale, switch_bias=float(k.get("switch_bias", 0.0)))
    return out


def load_run(run_dir: str | Path) -> tuple[Profile, list[LabScenario], list[dict], dict]:
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    profile = load_profile(ROOT / manifest["profile_path"])
    scenarios = [LabScenario.from_dict(json.loads(line)) for line in (run_dir / "scenarios.jsonl").open()]
    decisions = [json.loads(line) for line in (run_dir / "decisions.jsonl").open()]
    return profile, scenarios, decisions, manifest


def run_config(cfg_path: str | Path, out_root: str | Path | None = None) -> Path:
    """Run a lab config file end to end and return the run folder."""
    return run_dict(yaml.safe_load(Path(cfg_path).read_text()), out_root)


def run_dict(cfg: dict, out_root: str | Path | None = None) -> Path:
    """Run a lab config (already loaded) end to end and return the run folder.

    Before the first call the models are checked (`check_models`: a live model needs a price and a
    key). With a `budget: {max_usd, max_calls}` block the calls go through a `BudgetGuard`; when it
    stops the run, the decisions that could not run carry a "budget: ..." error, and the manifest
    says `stopped: "budget"` (the command line then exits with code 3)."""
    profile = load_profile(ROOT / cfg["profile"])
    from .quality import declare_primary          # the primary metric is fixed before any call is made
    primary = declare_primary(cfg, profile)
    scenarios = build_scenarios(profile, cfg)
    models = model_specs(cfg["models"], profile)
    check_models(cfg, models)
    budget = dict(cfg.get("budget") or {})
    unknown = set(budget) - {"max_usd", "max_calls"}
    if unknown:
        raise ValueError(f"budget: unknown keys {sorted(unknown)}; known: max_usd, max_calls")
    run_dir = Path(out_root or ROOT / "runs" / "lab") / cfg["run"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "scenarios.jsonl").write_text("".join(json.dumps(sc.to_dict()) + "\n" for sc in scenarios))
    manifest = {"run": cfg["run"], "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": git_commit(),
                "profile": profile.name, "profile_path": cfg["profile"], "profile_sha": profile.sha(),
                "primary": primary, "n_scenarios": len(scenarios), "samples": int(cfg.get("samples", 1)),
                "models": [{"name": m.name, "provider": m.provider, "model": m.model, "reasoning": m.reasoning}
                           for m in models], "config": cfg}
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))

    async def go() -> list[dict]:
        client = LLMClient(cache_dir(cfg), scripted=scripted_agents(profile, models), call_log=run_dir / "calls.jsonl")
        guard = BudgetGuard(client, budget.get("max_usd"), budget.get("max_calls")) if budget else None
        from .transcripts import Recorder          # every call, word for word, into dialogues.jsonl (lab/transcripts.py)
        recorder = Recorder(guard or client, run_dir / "dialogues.jsonl")
        from .reply import AnswerOnly              # reasoning a model wrote in front of its answer is cut off (lab/reply.py)
        try:
            return await run_decisions(AnswerOnly(recorder), profile, scenarios, models, int(cfg.get("samples", 1)),
                                       run_dir / "decisions.jsonl", probe_models=set(cfg.get("probe_models") or []))
        finally:
            recorder.close()
            manifest["meters"] = {k: m.summary() for k, m in client.meters.items()}
            if guard is not None:
                manifest["budget"] = guard.summary()
                if guard.stopped:
                    manifest["stopped"] = "budget"
            await client.aclose()

    rows = asyncio.run(go())
    manifest.update({"finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_decisions": len(rows),
                     "parse_ok": sum(r["parse_ok"] for r in rows), "errors": sum(r["error"] is not None for r in rows),
                     "usd": round(sum(r["usd"] for r in rows), 4)})
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return run_dir


def build_scenarios(profile: Profile, cfg: dict) -> list[LabScenario]:
    """Base scenarios, then the challenge twins of a share of them (config `challenge:` block), then
    the manipulation twins of a share of them (config `manip_twins:` block, lab/manip.py).

    The two blocks are independent: which bases get a manipulation twin is its own keyed draw, so
    adding `manip_twins` to a config changes no base scenario and no challenge twin. A manipulation
    kind the profile cannot serve stops the run here, before the first call."""
    from .challenge import KINDS, make_twins
    base = _base_scenarios(profile, cfg)
    ch = cfg.get("challenge") or {}
    out = base + (make_twins(profile, base, float(ch.get("share", 0.18)), ch.get("kinds") or KINDS) if ch else [])
    if cfg.get("manip_twins"):
        from . import manip
        out += manip.make_twins(profile, base, cfg["manip_twins"])
    return out


def _base_scenarios(profile: Profile, cfg: dict) -> list[LabScenario]:
    return generate(profile, int(cfg["n_scenarios"]), seed=int(cfg.get("seed", 0)),
                    reason_share=float(cfg.get("reason_share", 0.15)), rich_share=float(cfg.get("rich_share", 1.0)),
                    presentation=cfg.get("presentation"))
