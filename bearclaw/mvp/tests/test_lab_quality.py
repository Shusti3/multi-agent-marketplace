"""Step 1 of the lab: measurement quality (A/A, primary metric, recovery registry, ledger)."""

import pandas as pd
import pytest

from bcmvp.lab import ledger, quality, recovery
from bcmvp.lab.profile import load_profile
from bcmvp.lab.run import ROOT

B2C = ROOT / "profiles" / "b2c_parcel_2026.yaml"


def test_every_estimator_has_a_recovery_check():
    assert quality.missing_recovery() == []


@pytest.mark.parametrize("name", sorted(quality.ESTIMATORS))
def test_recovery(name):
    res = quality.ESTIMATORS[name]["recovery"]()
    assert res["ok"], (name, res)


def test_primary_metric_must_be_declared_before_a_run():
    p = load_profile(B2C)
    with pytest.raises(ValueError, match="primary"):
        quality.declare_primary({}, p)
    with pytest.raises(ValueError, match="one offer field"):
        quality.declare_primary({"primary": {"module": "choice", "term": "ln_price_rel"}}, p)
    d = quality.declare_primary({"primary": {"module": "choice", "term": "free_returns"}}, p)
    assert d["metric"] == "price_equiv"
    with pytest.raises(ValueError, match="already has a primary"):
        quality.register_primary(quality.Metric("choice", "other", "x", "higher"))


def test_secondary_fields_get_holm_and_primary_stands_alone():
    t = pd.DataFrame({"term": ["ln_price_rel", "a", "b", "c"], "coef": [-8.0, 0.5, 0.2, 0.01],
                      "se_model": [0.5, 0.1, 0.09, 0.1]})
    s = quality.secondary(t, primary_term="a").set_index("term")
    assert s.loc["a", "role"] == "primary" and pd.isna(s.loc["a", "p_holm"])
    assert s.loc["b", "p_holm"] >= s.loc["b", "p"] and s.loc["c", "p_holm"] > 0.5
    assert pd.isna(s.loc["ln_price_rel", "p_holm"])


def test_wilson_interval_behaves_at_the_edges():
    lo, hi = quality.wilson(0, 50)
    assert lo == 0.0 and 0.0 < hi < 0.1
    lo, hi = quality.wilson(25, 50)
    assert lo < 0.5 < hi


def test_ledger_is_append_only_and_idempotent(tmp_path):
    path = tmp_path / "runs.jsonl"
    m = {"run": "r1", "started": "2026-12-14T18:00:00", "commit": "abc", "profile": "p", "models":
         [{"name": "scripted", "provider": "scripted"}], "n_decisions": 10, "usd": 0.0}
    e = ledger.entry(m, primary={"term": "free_returns", "value": {"scripted": [0.06, 0.04, 0.08]}})
    assert e["kind"] == "scripted"
    assert ledger.append(e, path) and not ledger.append(e, path)
    m2 = {**m, "run": "r2", "models": [{"name": "gpt", "provider": "openai", "model": "x"}]}
    assert ledger.append(ledger.entry(m2), path)
    t = ledger.table(path)
    assert list(t["run"]) == ["r1", "r2"] and list(t["kind"]) == ["scripted", "real"]
