"""The real-model configs for the AWS runner (`configs/vm_*.yaml`) fit the runner's model gate.

The gate (bearclaw/infra/aws/bedrock_proxy.py) refuses a call whose model is not in its allowlist,
whose output cap is missing or above the listed one, or whose reasoning setting is not listed, and
it prices every call itself. A config that breaks one of these rules fails on the VM, after the run
was started, with a 403 on every call. A config that prices a model BELOW the gate makes the lab's
own budget stop later than the gate's. Both are found here, with no network.

`ALLOW` is a copy of the gate's `models.allow.yaml` (infra commit 4dc2e56): the seven models that AWS
itself sells on Bedrock, at the list price (us-east-1, per 1M tokens) times 1.1, rounded up.
CREDIT ONLY is the owner's rule of 2026-12-15: nothing may be charged to a card, so models billed
through AWS Marketplace (Anthropic Claude, OpenAI GPT-6) or by Google (Gemini) are in no vm_ config,
and `test_no_vm_config_names_a_model_outside_the_credit` keeps it that way.
When that file changes, change the copy and the configs together.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from bcmvp.lab import canary
from bcmvp.lab import run as lab_run

ROOT = Path(__file__).resolve().parents[1]
FILES = sorted((ROOT / "configs").glob("vm_*.yaml"))

# model id -> the gate's rule for it
ALLOW = {
    "qwen.qwen3-next-80b-a3b": dict(price_in=0.16, price_out=1.35, max_out=1200, reasoning={"none"}),
    "qwen.qwen3-32b-v1:0": dict(price_in=0.17, price_out=0.70, max_out=1200, reasoning={"none"}),
    "openai.gpt-oss-120b-1:0": dict(price_in=0.17, price_out=0.70, max_out=3000, reasoning={"low", "medium"}),
    "mistral.mistral-large-3-675b-instruct": dict(price_in=0.55, price_out=1.65, max_out=1200, reasoning={"none"}),
    "moonshotai.kimi-k2.5": dict(price_in=0.66, price_out=3.30, max_out=1200, reasoning={"none"}),
    "zai.glm-5": dict(price_in=1.10, price_out=3.55, max_out=1200, reasoning={"none"}),
    "deepseek.v3.2": dict(price_in=0.70, price_out=2.10, max_out=1200, reasoning={"none"}),
}
NAMES = {"qwen", "deepseek", "gpt-oss", "gpt-oss-medium", "mistral", "kimi", "glm", "qwen-probe", "deepseek-probe", "qwen-small"}
MAKERS = {"alibaba", "deepseek", "openai", "mistral", "moonshot", "zai"}
WIDE, STRONG = ["qwen", "deepseek", "gpt-oss", "mistral"], ["kimi", "glm"]
GATE_RPM, GATE_CONCURRENCY, GATE_TOTAL_USD = 240, 8, 75.0
# every allowed model is on the gate's OpenAI-compatible route: (lab provider, base URL variable, dummy key variable), as bc-env sets them
ROUTE = ("openai", "BEDROCK_OPENAI_BASE_URL", "BEDROCK_PROXY_KEY")
NOT_CREDIT = ("anthropic", "claude", "gpt-6", "gemini", "us.openai")     # billed through Marketplace or by Google: never in a vm config
RUN_KEYS = {"n_scenarios", "profile"}  # a config for `python -m bcmvp.lab run` has both keys (survival has `profiles`)


def load(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def entries(cfg: dict) -> list[dict]:
    """Every model entry of a config: the buyers under `models`, or the one `seller_model`."""
    return list(cfg.get("models") or []) + ([cfg["seller_model"]] if cfg.get("seller_model") else [])


def test_there_are_vm_configs():
    assert len(FILES) >= 22, [f.name for f in FILES]


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_every_model_entry_fits_the_gate(path):
    cfg = load(path)
    found = entries(cfg)
    assert found, "a vm config without a model entry"
    assert "allow_unpriced" not in cfg, "a paid run must never switch the price check off"
    for m in found:
        assert m["model"] in ALLOW, f"{m['model']} is not in the gate's allowlist: every call would be refused"
        rule = ALLOW[m["model"]]
        assert (m["provider"], m["base_url_env"], m["api_key_env"]) == ROUTE
        assert 0 < int(m["max_tokens"]) <= rule["max_out"], "output cap above the gate's: every call would be refused"
        assert (m["price_in"], m["price_out"]) == (rule["price_in"], rule["price_out"]), \
            "the lab prices a call exactly as the gate does (lower: the lab's budget would stop later than the gate's)"
        assert (m["rpm"], m["concurrency"]) == (GATE_RPM, GATE_CONCURRENCY), "paced exactly like the gate"
        assert m.get("reasoning"), "the reasoning setting a model runs with must be stated"
        assert m.get("maker"), "who trained the model: several models share one endpoint"
        assert m.get("temperature") is None, "provider default only: some of these models refuse a set temperature"
        extra = m.get("extra") or {}
        assert not ({"stream", "n", "thinking", "reasoning", "output_config"} & set(extra)), "the gate refuses or does not check these"
        assert extra.get("new_tokens_param") is True, "the cap goes out as max_completion_tokens: the spelling the gate's smoke call proved"
        if rule["reasoning"] == {"none"}:
            assert "reasoning_effort" not in extra, "this model has no reasoning setting on the gate"
        else:
            assert str(extra["reasoning_effort"]) in rule["reasoning"], "a model with a reasoning dial must pin its setting"


def test_one_model_is_written_the_same_way_in_every_file():
    seen: dict[str, tuple[str, str]] = {}
    for path in FILES:
        for m in entries(load(path)):
            text = json.dumps(m, sort_keys=True)
            first = seen.setdefault(m["name"], (path.name, text))
            assert text == first[1], f"model {m['name']!r} differs between {first[0]} and {path.name}"
    assert set(seen) == NAMES
    makers = {json.loads(t)["maker"] for _, t in seen.values()}
    assert makers == MAKERS
    assert {json.loads(t)["model"] for _, t in seen.values()} == set(ALLOW), "every allowed model is used, and nothing else"


def test_no_vm_config_names_a_model_outside_the_credit():
    """Owner's rule, 2026-12-15: credit only. No model entry of any vm config, live or as a spare
    `*_claude` file, may point at Claude, GPT-6 or Gemini."""
    assert not [f.name for f in FILES if "claude" in f.name or "gpt6" in f.name or "gemini" in f.name]
    for path in FILES:
        for m in entries(load(path)):
            blob = json.dumps(m).lower()
            assert not [w for w in NOT_CREDIT if w in blob], f"{path.name}: {m['name']} is not paid by the AWS credit"
            assert "ANTHROPIC" not in m["base_url_env"] and "GEMINI" not in m["base_url_env"]


def test_wide_and_strong_runs_hold_the_agreed_models():
    """Wide = the four low-cost models, strong = the two strong ones (the kill criteria read the
    strong pair), and the first-contact and canary runs hold all six."""
    for path in FILES:
        cfg = load(path)
        names = [m["name"] for m in cfg.get("models") or []]
        if path.stem.endswith("_wide"):
            assert names == WIDE, path.name
        if path.stem.endswith("_strong"):
            assert names == STRONG, path.name
    by = {f.stem: load(f) for f in FILES}
    assert [m["name"] for m in by["vm_contact"]["models"]] == WIDE + STRONG == [m["name"] for m in by["vm_canary"]["models"]]
    assert by["vm_sellers"]["seller_model"]["name"] == "mistral"
    assert [m["name"] for m in by["vm_small_model"]["models"]] == ["qwen-small"]


@pytest.mark.parametrize("path", [f for f in FILES if RUN_KEYS <= set(load(f))], ids=lambda p: p.stem)
def test_run_configs_carry_a_budget_that_can_bind(path, monkeypatch):
    cfg = load(path)
    assert cfg["run"] == path.stem, "the run folder is named after the file"
    budget = cfg["budget"]
    assert set(budget) == {"max_usd", "max_calls"}
    assert 0 < budget["max_usd"] < GATE_TOTAL_USD, "a run the gate's total cap would cut in the middle"
    dry = lab_run.dry_run(cfg)
    assert budget["max_calls"] == dry["calls_at_most"], "max_calls is the run's own largest size, so it stops only a runaway"
    worst = sum(dry["calls_at_most"] / len(cfg["models"]) * m["max_tokens"] * m["price_out"] / 1e6 for m in cfg["models"])
    assert budget["max_usd"] < worst, "the money stop is above the worst case and could never bind"
    specs = lab_run.model_specs(cfg["models"])
    for name in {m["api_key_env"] for m in cfg["models"]}:
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError, match="is not set"):
        lab_run.check_models(cfg, specs)                    # no key variable: stopped before the first call
    for name in {m["api_key_env"] for m in cfg["models"]}:
        monkeypatch.setenv(name, "dummy")
    lab_run.check_models(cfg, specs)                        # priced, key set: allowed to start


def test_the_other_commands_have_what_they_need():
    by = {f.stem: load(f) for f in FILES}
    can = by["vm_canary"]
    assert set(can) == {"profile", "samples", "models"} and can["samples"] == 4
    assert yaml.safe_load((ROOT / can["profile"]).read_text())["profile"] in canary.manifest()
    assert by["vm_arena"]["max_calls"] <= 100 and by["vm_arena"]["seats"] == ["llm", "llm", "llm"]
    assert by["vm_sellers"]["seller_model"]["name"] == by["vm_arena"]["seller_model"]["name"]
    assert by["vm_sellers_b2b"]["pressure"] == ["fake_quote"] and "b2b" in by["vm_sellers_b2b"]["profile"]
    assert len(by["vm_contact"]["models"]) == 6 and by["vm_contact"]["n_scenarios"] <= 50
    assert len(can["models"]) == 6


def test_every_vm_file_names_its_own_command():
    """The first command of a file (in its header) runs that file."""
    for path in FILES:
        text = path.read_text()
        assert f"configs/{path.name}" in text[:1500], path.name
        assert "sudo bc-run --max-usd" in text[:1500]


def test_the_whole_plan_fits_under_the_gate_total():
    """The sum of the estimates written in the files' headers stays under the gate's total cap with
    room for a miss of one half (the estimates rest on guessed output tokens until step 0)."""
    import re
    est = [float(x) for f in FILES for x in re.findall(r"[Ee]stimated cost about \$([0-9]+\.[0-9]+)", f.read_text()[:1800])[:1]]
    est += [float(x) for f in FILES for x in re.findall(r"calls \(about \$([0-9]+\.[0-9]+)\)", f.read_text()[:1800])[:1]]
    assert len(est) == len(FILES), "every vm file states its estimated cost in its header"
    assert sum(est) * 1.4 < GATE_TOTAL_USD, f"plan ${sum(est):.2f}: no room left under the ${GATE_TOTAL_USD:.0f} cap"


def test_the_survival_config_sizes_and_budgets_each_profile_run():
    """`survival` runs one `run` per profile and applies the `budget` block to each of them. The
    block's `max_calls` is the largest run's own size, and its money stop is below every run's worst
    case, so it can bind."""
    cfg = load(ROOT / "configs" / "vm_survival_wide.yaml")
    shared = {k: v for k, v in cfg.items() if k not in ("run", "profiles", "pairs")}
    budget = cfg["budget"]
    assert set(budget) == {"max_usd", "max_calls"} and 0 < budget["max_usd"] < GATE_TOTAL_USD
    assert len(cfg["profiles"]) * budget["max_usd"] < GATE_TOTAL_USD / 3, "the four runs of one command take a small part of the total"
    names = {Path(p).stem for p in cfg["profiles"]}
    assert all(set(pair) <= names for pair in cfg["pairs"])
    sizes = []
    for p in cfg["profiles"]:
        first = load(ROOT / p)["attributes"][0]            # the primary metric `survival.run` declares for a profile
        term = first["name"] if first["kind"] != "cat" else f"{first['name']}={first['levels'][1]}"
        dry = lab_run.dry_run({**shared, "run": Path(p).stem, "profile": p, "primary": {"module": "choice", "term": term}})
        sizes.append(dry["calls_at_most"])
        worst = sum(dry["calls_at_most"] / len(cfg["models"]) * m["max_tokens"] * m["price_out"] / 1e6 for m in cfg["models"])
        assert budget["max_usd"] < worst
    assert budget["max_calls"] == max(sizes)


def test_the_sensor_config_is_sized_by_its_own_dry_run():
    from bcmvp.lab import sensor
    cfg = load(ROOT / "configs" / "vm_sensor.yaml")
    dry = sensor.dry(cfg)
    assert cfg["budget"]["max_calls"] == dry["calls_at_most"] == dry["unique_requests"] * len(cfg["models"])
    assert 0 < cfg["budget"]["max_usd"] < GATE_TOTAL_USD


def test_the_dial_and_probe_configs_name_entries_that_exist():
    """Question 1.5 compares two settings of ONE model on the scenarios of step 2a; question 0.4
    compares a probe entry with the sampled entry of the same model."""
    by = {f.stem: load(f) for f in FILES}
    dial = by["vm_dial_b2c"]
    low, high = dial["interpret"]["dial"]
    got = {m["name"]: m for m in dial["models"]}
    assert got[low]["model"] == got[high]["model"] == "openai.gpt-oss-120b-1:0"
    assert (got[low]["extra"]["reasoning_effort"], got[high]["extra"]["reasoning_effort"]) == ("low", "medium")
    std = by["vm_standard_b2c_wide"]
    same = ("profile", "seed", "samples", "reason_share", "rich_share", "challenge")
    assert all(dial[k] == std[k] for k in same) and dial["n_scenarios"] <= std["n_scenarios"], \
        "the dial run reuses the paid answers of step 2a only on the same scenarios"
    assert got["gpt-oss"] == next(m for m in std["models"] if m["name"] == "gpt-oss")
    probe = by["vm_probe_b2c"]
    names = {m["name"]: m for m in probe["models"]}
    for p in probe["probe_models"]:
        assert p in names and names[p]["extra"].get("logprobs") is True and names[p]["max_tokens"] <= 16
        assert names[p.removesuffix("-probe")]["model"] == names[p]["model"]
