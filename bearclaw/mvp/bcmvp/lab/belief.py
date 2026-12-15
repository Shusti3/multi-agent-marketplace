"""The belief box: read the buyer inside the conversation, then offer for the buyer you believe in.

Learning starts in the request itself. A buyer who writes "I have been burned before" is probably
not the buyer who writes "keep the cost down", and they should not get the same offer.

  hypotheses   buyer type x intent (hot = wants to order now, cold = comparing), from the profile;
  prior        how common each is (profile shares);
  evidence     dialogue acts: things the request signals (price, risk, speed, repeat, today,
               browsing). A SENSOR turns text into acts: keywords offline, or an LLM that only
               labels (it never prices);
  likelihood   P(act | hypothesis), LEARNED by counting over lab scenarios where the type is known;
  posterior    Bayes: prior x likelihood of the acts seen and of the acts not seen;
  offer        the candidate with the highest expected profit under the posterior MIXTURE of buyers
               (each hypothesis has its own taste weights, from a panel fit or, in tests, the truth);
  question     before offering, the box may ask ONE clarifying question. It asks only when the
               expected profit after the answer, minus the risk that asking loses the buyer, beats
               offering now (value of information in money, not in bits);
  highlight    the benefit in the chosen offer that this buyer most likely values but did not
               mention: what to point out proactively.

Everything here is arithmetic on a small table. The LLM, if used, is a sensor.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..core.llm import LLMClient, ModelSpec, parse_json_reply
from .market import Candidates, Episode, Truth, rival_features, win_prob
from .profile import NONE, Profile
from .quality import Metric, estimator, register_primary
from .scenario import LabScenario

register_primary(Metric("belief", "profit_lift_over_pooled", "share of possible profit when the offer follows the "
                        "belief about the buyer, minus the same when every buyer gets the one-size offer", "higher"))

Hyp = tuple[str, str]          # (buyer type, intent)


# ---- sensors --------------------------------------------------------------------------------------

class KeywordSensor:
    """Offline sensor: an act is present when one of its keywords is in the request. The keywords are
    the profile's English ones plus those of every language it declares (`languages.<code>.acts`),
    so the same request written in another declared language signals the same acts."""

    def __init__(self, profile: Profile) -> None:
        self.acts = {a: [k.lower() for k in kws] + profile.language_words("acts", a) for a, kws in profile.acts.items()}

    def __call__(self, request: str) -> frozenset[str]:
        low = request.lower()
        return frozenset(a for a, kws in self.acts.items() if any(k in low for k in kws))


class LLMSensor:
    """An LLM that only LABELS a request with acts from the profile's list (it never sees prices or
    costs). Use `await sensor.label(client, request)`; unknown labels are dropped."""

    def __init__(self, profile: Profile, spec: ModelSpec) -> None:
        self.names, self.spec = list(profile.acts), spec

    def prompt(self, request: str) -> list[dict]:
        system = ("You label a shopper's request. From this list, return the signals that the request clearly expresses: "
                  + ", ".join(self.names) + '.\nReply with one JSON object and nothing else: {"acts": ["<signal>", ...]}')
        return [{"role": "system", "content": system}, {"role": "user", "content": request}]

    async def label(self, client: LLMClient, request: str) -> frozenset[str]:
        res = await client.complete(self.spec, self.prompt(request), context={"request": request})
        got = (parse_json_reply(res.text) or {}).get("acts") if res.error is None else None
        return frozenset(a for a in (got if isinstance(got, list) else []) if a in self.names)


# ---- the box ----------------------------------------------------------------------------------------

def hypotheses(profile: Profile) -> list[Hyp]:
    return [(t.name, i) for t in profile.buyer_types for i in profile.intents]


def prior(profile: Profile) -> dict[Hyp, float]:
    return {(t.name, i): t.share * float(v["share"]) for t in profile.buyer_types for i, v in profile.intents.items()}


def learn_likelihood(profile: Profile, scenarios: list[LabScenario], sensor, smooth: float = 1.0) -> dict[Hyp, dict[str, float]]:
    """P(act | buyer type, intent) by counting over scenarios whose type is known (add-`smooth` smoothing).

    This is the box's "training": no gradient, one pass, and it can be redone on every new lab run or
    on a seller's own closed conversations once outcomes label them.
    """
    acts = list(profile.acts)
    count = {h: {a: 0.0 for a in acts} for h in hypotheses(profile)}
    n = {h: 0 for h in count}
    for sc in scenarios:
        h = (sc.buyer_type, sc.intent)
        n[h] += 1
        for a in sensor(sc.request):
            count[h][a] += 1
    return {h: {a: (count[h][a] + smooth) / (n[h] + 2 * smooth) for a in acts} for h in count}


def posterior(pri: dict[Hyp, float], like: dict[Hyp, dict[str, float]], seen: frozenset[str]) -> dict[Hyp, float]:
    """Bayes over the hypotheses: every act counts, the ones seen and the ones not seen."""
    logp = {}
    for h, p in pri.items():
        lp = np.log(max(p, 1e-12))
        for a, q in like[h].items():
            lp += np.log(q if a in seen else 1 - q)
        logp[h] = lp
    m = max(logp.values())
    w = {h: float(np.exp(v - m)) for h, v in logp.items()}
    z = sum(w.values())
    return {h: v / z for h, v in w.items()}


def entropy(post: dict[Hyp, float]) -> float:
    p = np.array([v for v in post.values() if v > 0])
    return float(-(p * np.log2(p)).sum())


def truth_weights(profile: Profile, cands: Candidates) -> dict[Hyp, np.ndarray]:
    """Taste weights per hypothesis from the scripted truth (tests and simulations only). With real
    buyer agents the same table comes from a panel fit per buyer type (estimate.segment_tables)."""
    noise = float(profile.truth.get("noise", 1.0))
    return {h: np.array([profile.type_weights(*h)[f] for f in cands.features]) / noise for h in hypotheses(profile)}


@dataclass
class Advice:
    offer: int                       # index of the candidate to make now
    ev: float                        # its expected profit under the posterior
    post: dict                       # posterior over (type, intent)
    question: str | None             # id of the question worth asking first (None = offer now)
    voi: float                       # expected profit gained by asking it (after the cost of asking)
    highlight: str | None            # field to point out proactively


class BeliefBox:
    def __init__(self, profile: Profile, cands: Candidates, weights: dict[Hyp, np.ndarray],
                 like: dict[Hyp, dict[str, float]], pri: dict[Hyp, float] | None = None, ask_drop: float = 0.03) -> None:
        self.profile, self.cands, self.weights, self.like = profile, cands, weights, like
        self.pri = pri or prior(profile)
        self.ask_drop = ask_drop                 # chance that a clarifying question loses the buyer
        self.hyps = list(self.pri)
        self.none_i = cands.features.index(NONE)

    def win_table(self, ep: Episode) -> np.ndarray:
        """Win chance of every candidate under every hypothesis (rows = hypotheses)."""
        rivals = rival_features(self.profile, ep, self.cands.features)
        return np.array([win_prob(self.weights[h], self.cands.X, rivals @ self.weights[h], float(self.weights[h][self.none_i]))
                         for h in self.hyps])

    def best(self, table: np.ndarray, post: dict[Hyp, float]) -> tuple[int, float]:
        mix = np.array([post[h] for h in self.hyps]) @ table
        ev = np.where(self.cands.allowed, mix * self.cands.profit, -np.inf)
        i = int(ev.argmax())
        return i, float(ev[i])

    def answer_prob(self, q: dict, h: Hyp) -> float:
        return float(q["p_yes"].get(h[0], q.get("default", 0.2)))

    def update_answer(self, post: dict[Hyp, float], q: dict, yes: bool) -> dict[Hyp, float]:
        w = {h: p * (self.answer_prob(q, h) if yes else 1 - self.answer_prob(q, h)) for h, p in post.items()}
        z = sum(w.values())
        return {h: v / z for h, v in w.items()}

    def value_of_question(self, table: np.ndarray, post: dict[Hyp, float], q: dict, ev_now: float) -> float:
        """Expected profit if we ask q first, minus offering now. Asking loses the buyer with chance ask_drop."""
        p_yes = sum(p * self.answer_prob(q, h) for h, p in post.items())
        after = 0.0
        for yes, p_a in ((True, p_yes), (False, 1 - p_yes)):
            if p_a > 1e-9:
                after += p_a * self.best(table, self.update_answer(post, q, yes))[1]
        return (1 - self.ask_drop) * after - ev_now

    def highlight(self, i: int, post: dict[Hyp, float], seen: frozenset[str]) -> str | None:
        """The benefit in offer i with the largest belief-weighted value that the buyer did not bring up."""
        _, attrs = self.cands.offers[i]
        best, arg = 0.0, None
        for a in self.profile.attributes:
            if attrs[a.name] == a.base or any(k in seen for k in (a.name, a.label)):
                continue
            gain = {f: v - a.encode(a.base)[f] for f, v in a.encode(attrs[a.name]).items()}
            val = sum(post[h] * sum(self.weights[h][self.cands.features.index(f)] * g for f, g in gain.items()) for h in self.hyps)
            mentioned = any(act in seen for act, kws in self.profile.acts.items() if any(k in " ".join(a.words()) for k in kws))
            if val > best and not mentioned:
                best, arg = val, a.name
        return arg

    def advise(self, ep: Episode, seen: frozenset[str], ask: bool = True) -> Advice:
        table = self.win_table(ep)
        post = posterior(self.pri, self.like, seen)
        i, ev = self.best(table, post)
        q_id, voi = None, 0.0
        if ask:
            for q in self.profile.questions:
                v = self.value_of_question(table, post, q, ev)
                if v > voi:
                    q_id, voi = q["id"], v
        return Advice(i, ev, post, q_id, voi, self.highlight(i, post, seen))

    def after_answer(self, ep: Episode, seen: frozenset[str], q_id: str, yes: bool) -> Advice:
        q = next(x for x in self.profile.questions if x["id"] == q_id)
        table = self.win_table(ep)
        post = self.update_answer(posterior(self.pri, self.like, seen), q, yes)
        i, ev = self.best(table, post)
        return Advice(i, ev, post, None, 0.0, self.highlight(i, post, seen))


# ---- evaluation -------------------------------------------------------------------------------------

def _draw(*key) -> float:
    return int.from_bytes(hashlib.sha256("|".join(map(str, key)).encode()).digest()[:8], "big") / 2**64


@estimator("belief_lift")
def evaluate(box: BeliefBox, eps: list[Episode], truth: Truth, sensor) -> pd.DataFrame:
    """One row per episode with the true expected profit of four policies and of the best possible offer.

      pooled       the one-size offer: best under the prior, the request is not read;
      belief       best under the posterior after reading the request;
      belief_ask   as belief, but asks one question when its value is positive. The (scripted) buyer
                   answers by its true type, and walks away with chance ask_drop (profit 0);
      oracle_type  best offer when the buyer's type and intent are known for certain.
    """
    rows = []
    certain = {h: {g: float(g == h) for g in box.hyps} for h in box.hyps}
    for ep in eps:
        sc = ep.scenario
        true_h = (sc.buyer_type, sc.intent)
        seen = sensor(sc.request)
        table, ev_true = box.win_table(ep), truth.expected_profit(ep)
        adv = box.advise(ep, seen)
        pooled = box.best(table, box.pri)[0]
        row = {"scenario_id": sc.scenario_id, "buyer_type": sc.buyer_type, "intent": sc.intent, "best": truth.best(ep)[1],
               "pooled": float(ev_true[pooled]), "belief": float(ev_true[adv.offer]),
               "oracle_type": float(ev_true[box.best(table, certain[true_h])[0]]),
               "p_true": adv.post[true_h], "top_is_true": max(adv.post, key=adv.post.get) == true_h,
               "entropy": entropy(adv.post), "asked": adv.question, "voi": adv.voi, "highlight": adv.highlight}
        if adv.question is None:
            row["belief_ask"] = row["belief"]
        else:
            q = next(x for x in box.profile.questions if x["id"] == adv.question)
            yes = _draw(sc.scenario_id, "answer", q["id"]) < box.answer_prob(q, true_h)
            stays = _draw(sc.scenario_id, "drop") >= box.ask_drop
            after = box.after_answer(ep, seen, q["id"], yes)
            row["belief_ask"] = float(ev_true[after.offer]) if stays else 0.0
            row["p_true_after"] = after.post[true_h]
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(rows: pd.DataFrame, reps: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Share of possible profit per policy with bootstrap intervals, and the lift of each over pooled."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(rows), size=(reps, len(rows)))
    best = rows["best"].to_numpy()
    out = []
    pooled_boot = rows["pooled"].to_numpy()[idx].sum(axis=1) / best[idx].sum(axis=1)
    for pol in ("pooled", "belief", "belief_ask", "oracle_type"):
        v = rows[pol].to_numpy()
        boot = v[idx].sum(axis=1) / best[idx].sum(axis=1)
        lift = boot - pooled_boot
        out.append({"policy": pol, "share": v.sum() / best.sum(), "lo": float(np.quantile(boot, 0.025)),
                    "hi": float(np.quantile(boot, 0.975)), "lift": float(v.sum() / best.sum() - rows["pooled"].sum() / best.sum()),
                    "lift_lo": float(np.quantile(lift, 0.025)), "lift_hi": float(np.quantile(lift, 0.975))})
    t = pd.DataFrame(out)
    t.attrs.update({"ask_rate": float(rows["asked"].notna().mean()), "top_is_true": float(rows["top_is_true"].mean()),
                    "p_true": float(rows["p_true"].mean()), "entropy": float(rows["entropy"].mean())})
    return t


def demo(profile: Profile, hint_noise: float = 0.4, n: int = 500, ask_drop: float = 0.03, seed: int = 80) -> pd.DataFrame:
    """Train the likelihood table on lab scenarios, then score the four policies on new buyers
    (scripted truth). `python -m bcmvp.lab belief <profile> --noise 0.4`."""
    from .market import PLAIN
    from .scenario import generate
    cands = Candidates(profile)
    sensor = KeywordSensor(profile)
    like = learn_likelihood(profile, generate(profile, 3000, seed=seed, presentation=PLAIN, hint_noise=hint_noise), sensor)
    eps = [Episode(sc, sc.offers[0].letter) for sc in generate(profile, n, seed=seed + 1, presentation=PLAIN, hint_noise=hint_noise)]
    box = BeliefBox(profile, cands, truth_weights(profile, cands), like, ask_drop=ask_drop)
    return summarize(evaluate(box, eps, Truth(profile, cands), sensor))
