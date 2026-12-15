"""Lab runner: profile + config -> scenarios -> decisions on disk.

Run folder (runs/lab/<run>/): manifest.json (what was asked, by which code and profile),
scenarios.jsonl, decisions.jsonl (one line per call: the parsed reply plus tokens, cost, errors).
Calls go through core.llm.LLMClient, so they are cached, metered, rate-limited and retried exactly
like the locked experiment's calls.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import inspect
import json
import math
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import yaml

from ..core.llm import LLMClient, ModelSpec, parse_json_reply
from ..modules.choice import normalize_choice
from .buyers import ScriptedBuyer, gumbel_u
from .profile import Profile, load_profile
from .scenario import (PROBE_NONE, LabScenario, counter_message, generate, offer_key, parse_ask, parse_counter, render,
                       reply_format, reveal_message, with_price)

ROOT = Path(__file__).resolve().parents[2]      # bearclaw/mvp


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
    choice = read_choice(profile, parsed.get("choice"), letters)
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


async def decide(client: LLMClient, profile: Profile, sc: LabScenario, spec: ModelSpec, sample: int,
                 probe: bool = False) -> dict:
    """One decision, in one to three calls.

    Optional moves the buyer may make before deciding, each at most once:
      ask      when a field is on request: {"ask": [...]} is answered with the requested details;
      counter  when the profile allows negotiation: {"counter": {"offer", "price"}} is answered by a
               fixed seller rule (accept down to capabilities.counter_accept of the offer's price;
               capabilities.counter_holdout of the acceptable counters are declined at random, as
               the control group that prices the concession).
    After an accepted counter the buyer decides on the scenario with the new price; the decision row
    carries `counter` so the analysis prices that offer correctly.
    """
    msgs = render(profile, sc, probe)
    ctx = {"scenario": sc, "probe": probe, "revealed": None, "countered": False}
    res = await client.complete(spec, msgs, sample=sample, context=ctx)
    row = {"scenario_id": sc.scenario_id, "model": spec.name, "sample": sample, "calls": 1, "probe": int(probe),
           "tokens_in": res.tokens_in, "tokens_out": res.tokens_out, "usd": res.usd,
           "latency_s": round(res.latency_s, 3), "cached": int(res.cached), "error": res.error,
           "raw": res.text[:2000]}

    async def follow_up(text: str, **ctx_update) -> None:
        nonlocal msgs, res
        ctx.update(ctx_update)
        msgs = msgs + [{"role": "assistant", "content": res.text}, {"role": "user", "content": text}]
        res = await client.complete(spec, msgs, sample=sample, context=ctx)
        row.update({"calls": row["calls"] + 1, "tokens_in": row["tokens_in"] + res.tokens_in,
                    "tokens_out": row["tokens_out"] + res.tokens_out, "usd": row["usd"] + res.usd,
                    "latency_s": round(row["latency_s"] + res.latency_s, 3), "error": res.error, "raw": res.text[:2000]})

    final = sc                                   # the scenario the buyer finally decides on
    if not probe:
        asked = (parse_json_reply(res.text) or {}).get("ask") if res.error is None and sc.hidden else None
        if asked is not None:
            revealed = parse_ask(profile, sc, asked)
            row["asked"] = revealed
            await follow_up(reveal_message(profile, sc, revealed), revealed=revealed)
        raw_counter = (parse_json_reply(res.text) or {}).get("counter") if res.error is None and profile.capabilities["negotiation"] else None
        if raw_counter is not None:
            c = parse_counter(sc, raw_counter)
            if c is None:
                await follow_up("That counter could not be read. Now decide. " + reply_format(profile, sc), countered=True)
                row["counter"] = {"valid": False}
            else:
                letter, price = c
                eligible = price >= float(profile.capabilities["counter_accept"]) * sc.offer(letter).price
                # a random share of acceptable counters is declined on purpose (the control group)
                held_out = eligible and gumbel_u(sc.scenario_id, sample, "holdout") < float(profile.capabilities["counter_holdout"])
                accepted = eligible and not held_out
                if accepted and price < sc.offer(letter).price:
                    final = with_price(sc, letter, price)
                # `seller` holds the offer KEY (scenario.offer_key), the name of the field is kept for old runs
                row["counter"] = {"valid": True, "letter": letter, "seller": offer_key(sc.offer(letter)), "price": price,
                                  "list": sc.offer(letter).price, "eligible": bool(eligible), "held_out": bool(held_out),
                                  "accepted": bool(accepted)}
                ctx["scenario"] = final
                await follow_up(counter_message(profile, sc, letter, price, accepted), countered=True)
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
        row.update(parse_decision(final, res.text, profile))
    return row


async def run_decisions(client: LLMClient, profile: Profile, scenarios: list[LabScenario], models: list[ModelSpec],
                        samples: int, out_path: Path | None = None, probe_models: set[str] | None = None) -> list[dict]:
    """Every (scenario, model, sample). Concurrency per model is enforced inside the client.

    Models named in probe_models answer in probe mode: one letter, read through token probabilities.
    One call then gives the whole probability vector, so they run a single sample.
    """
    probe_models = probe_models or set()
    jobs = [decide(client, profile, sc, spec, s, probe=spec.name in probe_models)
            for spec in models for sc in scenarios for s in range(1 if spec.name in probe_models else samples)]
    rows: list[dict] = []
    for i in range(0, len(jobs), 2000):                      # bounded batches keep memory flat on big runs
        rows += await asyncio.gather(*jobs[i:i + 2000])
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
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
    """Run a lab config (already loaded) end to end and return the run folder."""
    profile = load_profile(ROOT / cfg["profile"])
    from .quality import declare_primary          # the primary metric is fixed before any call is made
    primary = declare_primary(cfg, profile)
    scenarios = build_scenarios(profile, cfg)
    models = model_specs(cfg["models"], profile)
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
        client = LLMClient(ROOT / "cache" / "lab", scripted=scripted_agents(profile, models),
                           call_log=run_dir / "calls.jsonl")
        try:
            return await run_decisions(client, profile, scenarios, models, int(cfg.get("samples", 1)),
                                       run_dir / "decisions.jsonl", probe_models=set(cfg.get("probe_models") or []))
        finally:
            manifest["meters"] = {k: m.summary() for k, m in client.meters.items()}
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
