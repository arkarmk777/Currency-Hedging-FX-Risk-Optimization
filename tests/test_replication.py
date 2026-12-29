"""Cross-check the released results using aggregate tables, without vendor observations."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from optimal_hedge import training_fit

OUT = ROOT / "data" / "results"


def test_fit_ignores_future_exposures_and_returns():
    rng = np.random.default_rng(724)
    idx = pd.date_range("2008-01-01", periods=180, freq="ME")
    cut = "2017-12-31"
    currencies = ["EUR", "GBP"]
    fx = pd.DataFrame(rng.normal(0, .02, (len(idx), 2)), index=idx, columns=currencies)
    local = -.08 * fx.EUR + rng.normal(0, .001, len(idx))
    weights = pd.DataFrame(.15, index=idx, columns=currencies)
    expected = training_fit(local, fx, weights, currencies, cut)
    weights.loc["2018":, "EUR"] = .65
    local.loc["2018":] *= -10
    fx.loc["2018":] *= 10
    actual = training_fit(local, fx, weights, currencies, cut)
    assert 0 < expected[1].EUR < 1
    for a, b in zip(actual, expected):
        pd.testing.assert_series_equal(a, b)


def test_same_start_and_independent_tables():
    summary = pd.read_csv(OUT / "policy_comparison.csv", index_col=0)
    secondary = pd.read_csv(OUT / "opt_oos_2018_2026.csv", index_col=0)
    assert summary.shape[0] == 9
    assert (summary.start == "2018-01-01").all() and (summary.end == "2026-09-30").all()
    assert (summary.n_rolls == 105).all()
    for left, right in [("Unhedged", "Unhedged"), ("Full hedge", "100% of all 14 currencies"),
                        ("G3 rolling", "Proxy hedge, rolling 36m: EUR + JPY + GBP"), ("Static 50%", "Static 50%")]:
        for metric in ["cagr_pct", "monthly_vol_ann_pct", "max_drawdown_pct"]:
            assert summary.loc[left, metric] == pytest.approx(secondary.loc[right, metric], abs=.00006)
    v = summary.monthly_vol_ann_pct
    frac = 100 * (v.Unhedged - v) / (v.Unhedged - v["Full hedge"])
    np.testing.assert_allclose(frac, summary.share_of_full_monthly_vol_cut_pct, atol=.0001)
    risk = pd.read_csv(OUT / "policy_var.csv")
    assert set(risk.policy) == set(summary.index)
    assert risk.groupby(["policy", "method", "level_pct"]).size().eq(1).all()
    assert len(risk) == 9 * 3 * 2
    for key in ["first_forecast", "last_forecast", "n_days"]:
        assert risk[key].nunique() == 1
    assert risk.last_forecast.iloc[0] == summary.end.iloc[0]


def test_roll_benchmark_identical():
    dynamic = pd.read_csv(OUT / "dynamic_metrics.csv", index_col=0).loc["static50"]
    fixed = pd.read_csv(OUT / "opt_policies_metrics.csv", index_col=0).loc["Static 50%"]
    for metric in ["cagr_pct", "ann_vol_pct", "monthly_vol_ann_pct", "max_drawdown_pct"]:
        assert dynamic[metric] == pytest.approx(fixed[metric], abs=.0001)


def test_public_data_boundaries():
    files = (ROOT / "public_tables.txt").read_text().splitlines()
    assert len(files) == len(set(files))
    for name in files:
        assert name == Path(name).name and (OUT / name).is_file()
        assert not name.endswith("_daily.csv") and "_panel_" not in name
        assert name not in {"hedge_forward_premium_monthly.csv", "basket_cell_indices_usd.csv"}
