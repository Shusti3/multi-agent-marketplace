"""Question 6.1: how well does a MODEL read the buyer type and the intent from the request?

The belief box (lab/belief.py) reads a request through a SENSOR: something that turns the text
into dialogue acts (price, risk, speed, ...). Offline the sensor is a keyword list. This module
puts a model in the sensor's seat (`belief.LLMSensor`: it only labels, it never sees a price) and
scores it. Command: `python -m bcmvp.lab sensor <config>`.

What one run does:

  requests     train and test scenarios are generated exactly as `belief.demo` does (plain
               presentation, `hint_noise`, seeds `seed` and `seed + 1`). Every UNIQUE request text
               of the two sets is labelled once per model: one call per (model, unique request).
               Two identical calls are never in flight together (both would be paid);
  likelihood   per sensor, P(act | buyer type, intent) is learned by counting on the train
               scenarios with that sensor's labels (`belief.learn_likelihood`);
  score        on the test scenarios: is the hypothesis the box believes most the true one
               (`top_is_true`, the primary metric), is the type right, is the intent right, how
               much belief sits on the truth (`p_true`), and what the belief is worth in profit
               (`belief.evaluate`, `belief.summarize`);
  reference    the keyword sensor on the same requests, row `keyword (no model)`. It is a
               reference, not the truth: a model may disagree with it and be right;
  floor        `prior only (no sensor)`: the request is not read at all.

A request that a model left unlabelled (a provider error, a call the run budget refused, a reply
that is not the JSON that was asked for) counts as "no acts seen" in the scoring and is counted in
the table. The profit rows use the profile's scripted taste weights, which are assumptions: only
the sensor is a model.

A model entry with provider "scripted" is answered by a stand-in that labels with the keyword
sensor (`ScriptedSensor`), so the command runs offline and has a known answer: with no drop and no
garbage its row equals the reference row.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from ..core.llm import LLMClient, ModelSpec, parse_json_reply
from . import belief
from .market import PLAIN, Candidates, Episode, Truth
from .profile import Profile, load_profile
from .quality import Metric, register_primary, wilson
from .scenario import LabScenario, generate

register_primary(Metric("sensor", "top_is_true", "share of test requests whose true (buyer type, intent) is the "
                        "hypothesis the belief box believes most after reading the sensor's labels", "higher"))

KEYWORD = "keyword (no model)"            # name of the reference row
FLOOR = "prior only (no sensor)"          # name of the floor row
KNOWN_KEYS = {"run", "profile", "train", "test", "seed", "hint_noise", "ask_drop", "models", "budget", "cache_dir",
              "allow_unpriced"}
# the numbers of a row that describe the sensor (everything but its name and kind)
METRICS = ["unique", "labelled", "readable", "errors", "unreadable", "agree_keyword", "top_is_true", "top_lo", "top_hi",
           "type_right", "intent_right", "p_true", "share_pooled", "share_belief", "share_belief_ask", "share_oracle_type",
           "lift_belief", "lift_belief_lo", "lift_belief_hi", "lift_ask", "lift_ask_lo", "lift_ask_hi", "ask_rate"]


# ---- the offline stand-in ---------------------------------------------------------------------------

def _draw(*key: Any) -> float:
    """A number in [0, 1) that depends only on the key (no random state)."""
    return int.from_bytes(hashlib.sha256("|".join(map(str, key)).encode()).digest()[:8], "big") / 2**64


class ScriptedSensor:
    """Offline stand-in for a sensor model: it labels the request with the keyword sensor.

    drop      each act the keyword sensor finds is left out with this chance (a sensor that misses
              signals);
    garbage   this share of requests gets a reply that is not the JSON that was asked for.
    Both draws are keyed on the request text (and the act), so a rerun gives the same replies.
    With drop 0 and garbage 0 its labels are the keyword sensor's, exactly. It reads the request
    from the prompt (the user message), as a model would."""

    def __init__(self, profile: Profile, drop: float = 0.0, garbage: float = 0.0) -> None:
        self.keyword, self.drop, self.garbage = belief.KeywordSensor(profile), float(drop), float(garbage)

    def __call__(self, messages: list[dict], context: dict) -> str:
        request = messages[-1]["content"]
        if _draw(request, "garbage") < self.garbage:
            return "I am not sure which signals apply here."
        return json.dumps({"acts": sorted(a for a in self.keyword(request) if _draw(request, a, "drop") >= self.drop)})


def _code_sha() -> str:
    """Short hash of this file's source: part of the cache key of a stand-in's answers, so editing
    the stand-in can never serve its old answers from the cache."""
    try:
        return hashlib.sha256(inspect.getsource(inspect.getmodule(ScriptedSensor)).encode()).hexdigest()[:12]
    except (OSError, TypeError):
        return "unknown"


# ---- config -> requests and models --------------------------------------------------------------------

def check_config(cfg: dict) -> None:
    """Stop before anything runs on a config key this command does not know, on a missing key, and
    on a `budget` block with a key other than `max_usd` and `max_calls`."""
    unknown = set(cfg) - KNOWN_KEYS
    if unknown:
        raise ValueError(f"sensor config: unknown keys {sorted(unknown)}; known: {sorted(KNOWN_KEYS)}")
    missing = {"run", "profile", "train", "test", "models"} - set(cfg)
    if missing:
        raise ValueError(f"sensor config: missing keys {sorted(missing)}")
    if not cfg["models"]:
        raise ValueError("sensor config: `models` needs at least one model entry (each one is a sensor)")
    if int(cfg["train"]) < 1 or int(cfg["test"]) < 1:
        raise ValueError("sensor config: `train` and `test` must be at least 1")
    bad = set(cfg.get("budget") or {}) - {"max_usd", "max_calls"}
    if bad:
        raise ValueError(f"budget: unknown keys {sorted(bad)}; known: max_usd, max_calls")


def requests_of(profile: Profile, cfg: dict) -> tuple[list[LabScenario], list[LabScenario], list[str]]:
    """(train scenarios, test scenarios, unique request texts in order of first appearance). The
    scenarios are those `belief.demo` builds: plain presentation, the config's `hint_noise`, seed
    `seed` for the train set and `seed + 1` for the test set."""
    seed, noise = int(cfg.get("seed", 80)), float(cfg.get("hint_noise", 0.4))
    train = generate(profile, int(cfg["train"]), seed=seed, presentation=PLAIN, hint_noise=noise)
    test = generate(profile, int(cfg["test"]), seed=seed + 1, presentation=PLAIN, hint_noise=noise)
    return train, test, list(dict.fromkeys(sc.request for sc in train + test))


def sensor_specs(cfg: dict, profile: Profile) -> list[ModelSpec]:
    """Model specs of the config's sensors. A scripted entry carries a hash of this file in its
    cache key. Two entries that would send the same call (same provider, model id and settings
    under two names) are refused: their identical calls would be in flight together and both be
    paid."""
    from .run import model_specs
    specs = model_specs(cfg["models"], profile)
    seen: dict[str, str] = {}
    for m in specs:
        if m.provider == "scripted":
            m.extra = {**m.extra, "code": _code_sha()}
        same = json.dumps([m.provider, m.model or m.name, m.temperature, m.max_tokens, m.extra], sort_keys=True, default=str)
        if same in seen:
            raise ValueError(f"sensor config: models {seen[same]!r} and {m.name!r} would send identical calls "
                             "(same provider, model and settings); keep one of them")
        seen[same] = m.name
    if len({m.name for m in specs}) != len(specs):
        raise ValueError("sensor config: two model entries share a name")
    return specs


def scripted_sensors(profile: Profile, specs: list[ModelSpec]) -> dict[str, ScriptedSensor]:
    """A stand-in for every model with provider "scripted": `extra: {scripted: {drop, garbage}}`."""
    out = {}
    for m in specs:
        if m.provider == "scripted":
            k = dict(m.extra.get("scripted") or {})
            unknown = set(k) - {"drop", "garbage"}
            if unknown:
                raise ValueError(f"model {m.name!r}: unknown scripted keys {sorted(unknown)}; known: drop, garbage")
            out[m.name] = ScriptedSensor(profile, drop=k.get("drop", 0.0), garbage=k.get("garbage", 0.0))
    return out


def dry(cfg: dict) -> dict:
    """What a sensor config would do, without making any call: the number of unique request texts,
    the most calls it can make (`calls_at_most`: unique requests x models, one call each) and an
    estimate of the input tokens (characters / 4 of every prompt, for all models together)."""
    from .run import ROOT
    check_config(cfg)
    profile = load_profile(ROOT / cfg["profile"])
    _, _, unique = requests_of(profile, cfg)
    prompt = belief.LLMSensor(profile, ModelSpec(name="dry", provider="scripted")).prompt
    chars = sum(len(m["content"]) for r in unique for m in prompt(r))
    return {"run": cfg["run"], "profile": profile.name, "train": int(cfg["train"]), "test": int(cfg["test"]),
            "unique_requests": len(unique), "calls_at_most": len(unique) * len(cfg["models"]),
            "input_tokens": chars // 4 * len(cfg["models"]), "budget": cfg.get("budget")}


# ---- labelling --------------------------------------------------------------------------------------

async def label_requests(client: Any, profile: Profile, spec: ModelSpec, requests: list[str]) -> list[dict]:
    """Ask one sensor model to label every request once. One record per request, in order:
    `request`, `acts` (sorted list of known acts, or None when the request stayed unlabelled),
    `raw` (the reply text), `error` (a provider error or a "budget: ..." refusal, else None).

    The prompt is `belief.LLMSensor.prompt(request)` and a reply is read as `LLMSensor.label` reads
    it: the "acts" list of the JSON reply, unknown labels dropped. Requests go out in chunks of the
    model's `concurrency`, so a run budget (`run.BudgetGuard`) is checked between chunks and a
    money limit is passed by at most one chunk. `requests` must hold no text twice."""
    sensor = belief.LLMSensor(profile, spec)

    async def one(request: str) -> dict:
        """Label one request and keep what came back."""
        res = await client.complete(spec, sensor.prompt(request), context={"request": request})
        got = (parse_json_reply(res.text) or {}).get("acts") if res.error is None else None
        acts = sorted(a for a in got if isinstance(a, str) and a in sensor.names) if isinstance(got, list) else None
        return {"request": request, "acts": acts, "raw": res.text[:2000], "error": res.error}

    out: list[dict] = []
    step = max(1, int(spec.concurrency or 1))
    for i in range(0, len(requests), step):
        out += await asyncio.gather(*(one(r) for r in requests[i:i + step]))
    return out


# ---- scoring ----------------------------------------------------------------------------------------

def _marginal(post: dict, part: int) -> str:
    """The most believed buyer type (part 0) or intent (part 1), summed over the other part."""
    mass: dict[str, float] = {}
    for h, p in post.items():
        mass[h[part]] = mass.get(h[part], 0.0) + p
    return max(mass, key=mass.get)


def _reading(posts: list[dict], test: list[LabScenario]) -> tuple[dict, dict]:
    """How well a list of posteriors (one per test scenario) names the true buyer: the share whose
    most believed hypothesis is the true one with its Wilson interval, the share with the type
    right, with the intent right, the mean belief on the truth; and the confusion counts
    {true type: {most believed type: n}}."""
    n = len(test)
    hits = sum(max(post, key=post.get) == (sc.buyer_type, sc.intent) for post, sc in zip(posts, test))
    lo, hi = wilson(hits, n)
    confusion: dict[str, dict[str, int]] = {}
    for post, sc in zip(posts, test):
        row = confusion.setdefault(sc.buyer_type, {})
        believed = _marginal(post, 0)
        row[believed] = row.get(believed, 0) + 1
    return ({"top_is_true": hits / n, "top_lo": lo, "top_hi": hi,
             "type_right": sum(_marginal(post, 0) == sc.buyer_type for post, sc in zip(posts, test)) / n,
             "intent_right": sum(_marginal(post, 1) == sc.intent for post, sc in zip(posts, test)) / n,
             "p_true": float(np.mean([post[(sc.buyer_type, sc.intent)] for post, sc in zip(posts, test)]))}, confusion)


def score_sensor(profile: Profile, cands: Candidates, truth: Truth, train: list[LabScenario], test: list[LabScenario],
                 unique: list[str], labels: dict[str, frozenset | None], keyword: dict[str, frozenset],
                 errors: int = 0, ask_drop: float = 0.03) -> tuple[dict, dict]:
    """One sensor's row and its confusion counts.

    `labels` maps a request text to the acts the sensor returned, or to None (or is missing the
    text) when the request stayed unlabelled; an unlabelled request is scored as "no acts seen".
    `errors` is how many of the unlabelled ones had a provider error or a budget refusal; the rest
    of them are counted as `unreadable`. The profit columns come from `belief.evaluate` on the test
    scenarios with the profile's scripted taste weights (assumptions)."""
    def sensor(request: str) -> frozenset:
        """The acts this sensor saw in a request: none when it left the request unlabelled."""
        got = labels.get(request)
        return frozenset() if got is None else frozenset(got)

    labelled = sum(labels.get(r) is not None for r in unique)
    like = belief.learn_likelihood(profile, train, sensor)
    pri = belief.prior(profile)
    reading, confusion = _reading([belief.posterior(pri, like, sensor(sc.request)) for sc in test], test)
    box = belief.BeliefBox(profile, cands, belief.truth_weights(profile, cands), like, ask_drop=ask_drop)
    t = belief.summarize(belief.evaluate(box, [Episode(sc, sc.offers[0].letter) for sc in test], truth, sensor))
    by = t.set_index("policy")
    row = {"unique": len(unique), "labelled": labelled, "readable": labelled / len(unique), "errors": int(errors),
           "unreadable": len(unique) - labelled - int(errors),
           "agree_keyword": sum(sensor(r) == keyword[r] for r in unique) / len(unique), **reading,
           **{f"share_{p}": float(by.loc[p, "share"]) for p in ("pooled", "belief", "belief_ask", "oracle_type")},
           "lift_belief": float(by.loc["belief", "lift"]), "lift_belief_lo": float(by.loc["belief", "lift_lo"]),
           "lift_belief_hi": float(by.loc["belief", "lift_hi"]), "lift_ask": float(by.loc["belief_ask", "lift"]),
           "lift_ask_lo": float(by.loc["belief_ask", "lift_lo"]), "lift_ask_hi": float(by.loc["belief_ask", "lift_hi"]),
           "ask_rate": float(t.attrs["ask_rate"])}
    return row, confusion


def floor_row(profile: Profile, test: list[LabScenario], unique: list[str], reference: dict) -> tuple[dict, dict]:
    """The row of "no sensor at all": the belief is the prior for every request, so the box makes
    the one-size offer (`share_pooled` of the reference row, lift 0) and never asks."""
    pri = belief.prior(profile)
    reading, confusion = _reading([pri] * len(test), test)
    nan = float("nan")
    return ({"unique": len(unique), "labelled": 0, "readable": nan, "errors": 0, "unreadable": 0, "agree_keyword": nan,
             **reading, "share_pooled": reference["share_pooled"], "share_belief": reference["share_pooled"],
             "share_belief_ask": reference["share_pooled"], "share_oracle_type": reference["share_oracle_type"],
             "lift_belief": 0.0, "lift_belief_lo": 0.0, "lift_belief_hi": 0.0, "lift_ask": 0.0, "lift_ask_lo": 0.0,
             "lift_ask_hi": 0.0, "ask_rate": 0.0}, confusion)


# ---- the report -------------------------------------------------------------------------------------

def _pct(v: float, digits: int = 0) -> str:
    return "n/a" if v != v else f"{100 * v:.{digits}f}%"


def markdown(cfg: dict, profile: Profile, table: pd.DataFrame, confusion: dict[str, dict], scripted: bool,
             stopped: str | None = None) -> str:
    """The report of a sensor run (`sensor.md`): the score table with the reference and the floor,
    the profit table, and per sensor the confusion of true type against most believed type."""
    noise = float(cfg.get("hint_noise", 0.4))
    L = [f"# Model as sensor (question 6.1): {cfg['run']}", "",
         f"Profile `{profile.name}`. Train {int(cfg['train'])} scenarios (to learn which signals each buyer gives), "
         f"test {int(cfg['test'])} scenarios (scored), {int(table['unique'].iloc[0])} unique request texts, each "
         "labelled once per model.", ""]
    if scripted:
        L += ["**Every sensor in this run is an offline stand-in: this run checks the pipeline, it says nothing about "
              "real models.**", ""]
    if stopped:
        L += [f"**STOPPED BY THE RUN BUDGET ({stopped}): part of the requests were never labelled. The numbers below "
              "treat them as requests with no signal. Raise the budget and run again (paid labels come from the cache).**", ""]
    L += [f"With `hint_noise` {noise:g}, {_pct(noise)} of the requests do not reveal the buyer type (half say nothing, half "
          "point at another type), so no sensor can name the type in all of them. The intent line is always there.", "",
          "## How well each sensor reads the buyer", "",
          "| sensor | requests it labelled | replies not readable | errors | same labels as the keyword sensor | "
          "top belief is the true buyer | 95% interval | type right | intent right | belief on the truth |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in table.iterrows():
        floor = r["kind"] == "floor"
        L.append(f"| {r['sensor']} | {'none' if floor else _pct(r['readable'])} | {'' if floor else int(r['unreadable'])} | "
                 f"{'' if floor else int(r['errors'])} | {'' if floor else _pct(r['agree_keyword'])} | {_pct(r['top_is_true'])} | "
                 f"[{_pct(r['top_lo'])}, {_pct(r['top_hi'])}] | {_pct(r['type_right'])} | {_pct(r['intent_right'])} | "
                 f"{_pct(r['p_true'])} |")
    L += ["", f"`{KEYWORD}` is the offline keyword list on the same requests. It is a reference, not the truth: a model that "
          "disagrees with it can be right. A request a model left unlabelled (error, refused by the budget, unreadable "
          f"reply) is scored as a request with no signal. `{FLOOR}` does not read the request at all.", "",
          "## What the reading is worth to a seller", "",
          "Share of the possible profit when the offer follows the belief. **The buyers' tastes here are the profile's "
          "scripted weights, which are assumptions. Only the sensor is a model.**", "",
          "| sensor | one-size offer | offer by belief | belief + one question | type known for certain | "
          "lift of belief over one-size | 95% interval | asked a question in |", "|---|---|---|---|---|---|---|---|"]
    for _, r in table.iterrows():
        L.append(f"| {r['sensor']} | {_pct(r['share_pooled'], 1)} | {_pct(r['share_belief'], 1)} | {_pct(r['share_belief_ask'], 1)} | "
                 f"{_pct(r['share_oracle_type'], 1)} | {100 * r['lift_belief']:+.1f} | "
                 f"[{100 * r['lift_belief_lo']:+.1f}, {100 * r['lift_belief_hi']:+.1f}] | {_pct(r['ask_rate'])} |")
    types = [t.name for t in profile.buyer_types]
    L += ["", "## Which type each sensor believes, by true type", "",
          "Rows: the true buyer type of a test request. Columns: the type the box believes most after the sensor's labels.", ""]
    for name, conf in confusion.items():
        L += [f"### {name}", "", "| true type | " + " | ".join(types) + " |", "|---|" + "---|" * len(types)]
        for t in types:
            L.append(f"| {t} | " + " | ".join(str(conf.get(t, {}).get(b, 0)) for b in types) + " |")
        L.append("")
    return "\n".join(L)


# ---- running ----------------------------------------------------------------------------------------

def run_config(cfg_path: str | Path, out_root: str | Path | None = None) -> tuple[Path, pd.DataFrame]:
    """Run a sensor config file end to end and return (run folder, score table)."""
    return run_dict(yaml.safe_load(Path(cfg_path).read_text()), out_root)


def run_dict(cfg: dict, out_root: str | Path | None = None) -> tuple[Path, pd.DataFrame]:
    """Run a sensor config (already loaded) and return (run folder, score table).

    Config keys: run (folder name), profile, train (scenarios the likelihood is learned on), test
    (scenarios that are scored), seed (default 80), hint_noise (default 0.4), ask_drop (default
    0.03), models (model entries, each one a sensor; provider "scripted" is the offline stand-in),
    budget {max_usd, max_calls} (optional), cache_dir (optional), allow_unpriced (only for a model
    that is really free).

    Before the first call the models are checked (`run.check_models`: a live model needs a price
    and a key). With a budget the calls go through a `run.BudgetGuard`; when it stops the run the
    refused requests stay unlabelled, the report says so and the manifest carries
    `stopped: "budget"`.

    Writes into runs/lab/<run> (or out_root/<run>): sensor.md, sensor.csv (one row per sensor, the
    reference and the floor), labels.jsonl (one line per model and unique request: request, acts,
    keyword acts, raw reply, error), manifest.json and calls.jsonl. A real-model run is appended to
    the run ledger."""
    from . import ledger
    from .run import ROOT, BudgetGuard, cache_dir, check_models, git_commit
    check_config(cfg)
    profile = load_profile(ROOT / cfg["profile"])
    specs = sensor_specs(cfg, profile)
    check_models(cfg, specs)
    budget = dict(cfg.get("budget") or {})
    train, test, unique = requests_of(profile, cfg)
    kw = belief.KeywordSensor(profile)
    keyword = {r: kw(r) for r in unique}
    run_dir = Path(out_root or ROOT / "runs" / "lab") / cfg["run"]
    run_dir.mkdir(parents=True, exist_ok=True)
    primary = {"module": "sensor", "metric": "top_is_true"}
    manifest = {"run": cfg["run"], "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": git_commit(),
                "profile": profile.name, "profile_path": cfg["profile"], "profile_sha": profile.sha(), "primary": primary,
                "n_scenarios": len(train) + len(test), "n_unique": len(unique),
                "models": [{"name": m.name, "provider": m.provider, "model": m.model, "reasoning": m.reasoning} for m in specs],
                "config": cfg}
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))

    async def go() -> list[list[dict]]:
        client = LLMClient(cache_dir(cfg), scripted=scripted_sensors(profile, specs), call_log=run_dir / "calls.jsonl")
        guard = BudgetGuard(client, budget.get("max_usd"), budget.get("max_calls")) if budget else None
        from .reply import AnswerOnly              # reasoning a model wrote in front of its answer is cut off (lab/reply.py)
        reader = AnswerOnly(guard or client)
        try:
            return await asyncio.gather(*(label_requests(reader, profile, m, unique) for m in specs))
        finally:
            manifest["meters"] = {k: m.summary() for k, m in client.meters.items()}
            if guard is not None:
                manifest["budget"] = guard.summary()
                if guard.stopped:
                    manifest["stopped"] = "budget"
            await client.aclose()

    records = asyncio.run(go())
    with (run_dir / "labels.jsonl").open("w") as f:
        for m, recs in zip(specs, records):
            for r in recs:
                f.write(json.dumps({"model": m.name, "request": r["request"], "acts": r["acts"],
                                    "keyword": sorted(keyword[r["request"]]), "raw": r["raw"], "error": r["error"]}) + "\n")
    cands = Candidates(profile)
    truth, ask_drop = Truth(profile, cands), float(cfg.get("ask_drop", 0.03))
    ref, ref_conf = score_sensor(profile, cands, truth, train, test, unique, dict(keyword), keyword, ask_drop=ask_drop)
    rows, confusion = [], {}
    for m, recs in zip(specs, records):
        row, conf = score_sensor(profile, cands, truth, train, test, unique, {r["request"]: r["acts"] for r in recs}, keyword,
                                 errors=sum(r["error"] is not None for r in recs), ask_drop=ask_drop)
        rows.append({"sensor": m.name, "kind": "model", **row})
        confusion[m.name] = conf
    floor, floor_conf = floor_row(profile, test, unique, ref)
    rows += [{"sensor": KEYWORD, "kind": "reference", **ref}, {"sensor": FLOOR, "kind": "floor", **floor}]
    confusion.update({KEYWORD: ref_conf, FLOOR: floor_conf})
    table = pd.DataFrame(rows)[["sensor", "kind"] + METRICS]
    table.to_csv(run_dir / "sensor.csv", index=False)
    scripted = all(m.provider == "scripted" for m in specs)
    stopped = (manifest.get("budget") or {}).get("stopped") if manifest.get("stopped") else None
    (run_dir / "sensor.md").write_text(markdown(cfg, profile, table, confusion, scripted, stopped))
    primary = {**primary, "definition": "share of test requests whose true (buyer type, intent) is the hypothesis the "
               "belief box believes most", "value": {r["sensor"]: [float(r["top_is_true"]), float(r["top_lo"]), float(r["top_hi"])]
                                                     for r in rows}}
    unlabelled = sum(r["acts"] is None for recs in records for r in recs)
    manifest.update({"finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "primary": primary,
                     "n_decisions": sum(len(recs) for recs in records), "unlabelled": unlabelled,
                     "errors": sum(r["error"] is not None for recs in records for r in recs),
                     "usd": round(sum(m["usd"] for m in manifest["meters"].values()), 4)})
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    e = ledger.entry(manifest, primary=primary)
    if e["kind"] == "real":
        ledger.append(e)
    return run_dir, table
