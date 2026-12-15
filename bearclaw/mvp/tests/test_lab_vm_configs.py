"""The real-model configs for the AWS runner (`configs/vm_*.yaml`) fit the runner's model gate.

The gate (bearclaw/infra/aws/bedrock_proxy.py on the infra branch) refuses a call whose model is not
in its allowlist, whose output cap is missing or above the listed one, or whose reasoning setting is
not listed, and it prices every call itself. A config that breaks one of these rules fails on the
VM, after the run was started, with a 403 on every call. A config that prices a model BELOW the
gate makes the lab's own budget stop later than the gate's. Both are found here, with no network.

`ALLOW` is a copy of the gate's `models.allow.yaml` as read on 2026-12-15. When that file changes
(real prices, new ids), change the copy and the configs together: the prices here are the gate's
upper bounds, so they may only go down in both places at once.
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
    "us.anthropic.claude-sonnet-5-5": dict(route="anthropic", price_in=3.0, price_out=15.0, max_out=1200, reasoning={"none", "low"}),
    "us.anthropic.claude-haiku-5-5": dict(route="anthropic", price_in=0.75, price_out=3.75, max_out=1200, reasoning={"none", "low"}),
    "us.openai.gpt-6-sol": dict(route="openai", price_in=5.0, price_out=30.0, max_out=3000, reasoning={"none", "minimal", "low"}),
    "qwen.qwen3-next-80b-a3b": dict(route="openai", price_in=1.0, price_out=4.0, max_out=1200, reasoning={"none"}),
    "deepseek.v3.2": dict(route="openai", price_in=1.0, price_out=4.0, max_out=1200, reasoning={"none"}),
    "gemini-3.5-flash": dict(route="gemini", price_in=1.0, price_out=6.0, max_out=1200, reasoning={"none", "low"}),
}
GATE_RPM, GATE_CONCURRENCY, GATE_DAILY_USD = 20, 4, 25.0
# gate route -> (lab provider, variable with the gate's base URL, variable with the dummy key), as bc-env sets them
ROUTES = {"anthropic": ("anthropic", "BEDROCK_ANTHROPIC_BASE_URL", "BEDROCK_PROXY_KEY"),
          "openai": ("openai", "BEDROCK_OPENAI_BASE_URL", "BEDROCK_PROXY_KEY"),
          "gemini": ("openai", "GEMINI_OPENAI_BASE_URL", "GEMINI_API_KEY")}
RUN_KEYS = {"n_scenarios"}            # a config for `python -m bcmvp.lab run` has this key


def load(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def entries(cfg: dict) -> list[dict]:
    """Every model entry of a config: the buyers under `models`, or the one `seller_model`."""
    return list(cfg.get("models") or []) + ([cfg["seller_model"]] if cfg.get("seller_model") else [])


def test_there_are_vm_configs():
    assert len(FILES) >= 11, [f.name for f in FILES]


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_every_model_entry_fits_the_gate(path):
    cfg = load(path)
    found = entries(cfg)
    assert found, "a vm config without a model entry"
    assert "allow_unpriced" not in cfg, "a paid run must never switch the price check off"
    for m in found:
        assert m["model"] in ALLOW, f"{m['model']} is not in the gate's allowlist: every call would be refused"
        rule = ALLOW[m["model"]]
        provider, base_env, key_env = ROUTES[rule["route"]]
        assert (m["provider"], m["base_url_env"], m["api_key_env"]) == (provider, base_env, key_env)
        assert 0 < int(m["max_tokens"]) <= rule["max_out"], "output cap above the gate's: every call would be refused"
        assert m["price_in"] >= rule["price_in"] and m["price_out"] >= rule["price_out"], \
            "priced below the gate: the lab's budget would stop later than the gate's"
        assert m["rpm"] is not None and 0 < m["rpm"] <= GATE_RPM and 0 < m["concurrency"] <= GATE_CONCURRENCY
        assert m.get("reasoning"), "the reasoning setting a model runs with must be stated"
        assert m.get("maker"), "who trained the model: several models share one endpoint"
        assert m.get("temperature") is None, "provider default only: some of these models refuse a set temperature"
        extra = m.get("extra") or {}
        assert not ({"stream", "n", "thinking", "reasoning"} & set(extra)), "the gate refuses or does not check these"
        if "reasoning_effort" in extra:
            assert str(extra["reasoning_effort"]) in rule["reasoning"]
        if rule["route"] == "anthropic":
            assert extra == {"output_config": {"effort": "low"}}      # the one thinking control Claude accepts here


def test_one_model_is_written_the_same_way_in_every_file():
    seen: dict[str, tuple[str, str]] = {}
    for path in FILES:
        for m in entries(load(path)):
            text = json.dumps(m, sort_keys=True)
            first = seen.setdefault(m["name"], (path.name, text))
            assert text == first[1], f"model {m['name']!r} differs between {first[0]} and {path.name}"
    assert set(seen) == {"claude-sonnet", "claude-haiku", "gpt-sol", "qwen", "deepseek", "gemini-flash"}
    makers = {json.loads(t)["maker"] for _, t in seen.values()}
    assert len(makers) >= 5


@pytest.mark.parametrize("path", [f for f in FILES if RUN_KEYS & set(load(f))], ids=lambda p: p.stem)
def test_run_configs_carry_a_budget_that_can_bind(path, monkeypatch):
    cfg = load(path)
    assert cfg["run"] == path.stem, "the run folder is named after the file"
    budget = cfg["budget"]
    assert set(budget) == {"max_usd", "max_calls"}
    assert 0 < budget["max_usd"] < GATE_DAILY_USD, "a run the gate's daily cap would cut in the middle"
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
    assert len(by["vm_contact"]["models"]) == 6 and by["vm_contact"]["n_scenarios"] <= 50
