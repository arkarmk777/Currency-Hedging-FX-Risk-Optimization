"""Tests that run without the licensed data: hedge engine on made-up prices, statistics on simulated series, report against tables."""
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import build_basket as bb                                        # noqa: E402
import garch_var as gv                                           # noqa: E402
import robustness as rb                                          # noqa: E402
from ledger import hedge_engine                                   # noqa: E402
from extra_checks import toda_yamamoto                           # noqa: E402
from hedge_inference import stationary_bootstrap_idx             # noqa: E402

RES = ROOT / "data" / "results"


@pytest.fixture
def market():
    rng = np.random.default_rng(3)
    cal = pd.bdate_range("2020-01-01", "2020-12-31")
    cur = ["EUR", "JPY"]
    s = pd.DataFrame(np.exp(np.cumsum(rng.normal(0, 0.005, (len(cal), 2)), axis=0)), index=cal, columns=cur)
    E = pd.DataFrame({"EUR": 0.20, "JPY": 0.10}, index=cal)
    prem = pd.DataFrame({"EUR": 0.001, "JPY": 0.002}, index=cal)
    spread = pd.DataFrame(0.0003, index=cal, columns=cur)
    first = cal[rb.roll_days(cal, "M")[0]]
    return cal, cur, s, E, prem, spread, first


def ratios(first, cur, h):
    return pd.DataFrame(h, index=first, columns=cur)


def test_hedge_pnl_equals_forward_payoff(market):
    """Undo the daily NAV denominator before summing a single contract's P&L."""
    cal, cur, s, E, prem, spread, first = market
    r = pd.Series(.0002, index=cal)
    net, pnl, _, carry = hedge_engine(ratios(first, cur, 1.0), E, s, prem, spread, cal, underlying=r)
    nav = (1 + r + net).cumprod()
    a, b = first[3], first[4]
    window = (cal > a) & (cal <= b)
    scale = nav.shift() / nav.loc[a]
    spot_leg = (pnl - carry).mul(scale, axis=0)[window].sum()
    np.testing.assert_allclose(spot_leg, -E.loc[a] * (s.loc[b] / s.loc[a] - 1), atol=1e-12)
    np.testing.assert_allclose(carry.mul(scale, axis=0)[window].sum(), E.loc[a] * prem.loc[a], atol=1e-12)


def test_hedge_can_exceed_own_exposure(market):
    """Dollar P&L per unit of roll capital scales with size, even above a ratio of one."""
    cal, cur, s, E, prem, spread, first = market
    r = pd.Series(0.0, index=cal)

    def per_roll_dollar(h):
        net, pnl, _, _ = hedge_engine(ratios(first, cur, h), E, s, prem, spread, cal, underlying=r)
        nav = (1 + net).cumprod()
        base = nav.loc[first].reindex(cal).ffill().shift()
        return pnl.mul(nav.shift() / base, axis=0).iloc[1:]

    np.testing.assert_allclose(per_roll_dollar(1.5), 1.5 * per_roll_dollar(1.0), atol=1e-12)


def test_cost_scales_and_is_charged_at_each_roll(market):
    cal, cur, s, E, prem, spread, first = market
    r = pd.Series(.0001, index=cal)
    for mult in (0.5, 1.0):
        net, _, cost, _ = hedge_engine(ratios(first, cur, 1.0), E, s, prem, spread, cal, cost_mult=mult, underlying=r)
        per_invested_dollar = cost.sum(axis=1) / (1 + r + net)
        assert list(per_invested_dollar.index[per_invested_dollar > 0]) == list(first)
        np.testing.assert_allclose(per_invested_dollar.loc[first], mult * .30 * .0003)


def test_no_look_ahead_in_hedge(market):
    cal, cur, s, E, prem, spread, first = market
    r = pd.Series(.0001, index=cal)
    base = hedge_engine(ratios(first, cur, 1.0), E, s, prem, spread, cal, underlying=r)[0]
    s2, p2 = s.copy(), prem.copy()
    s2.loc[first[6]:] *= 1.5
    p2.loc[first[6]:] = 0.01
    changed = hedge_engine(ratios(first, cur, 1.0), E, s2, p2, spread, cal, underlying=r)[0]
    before = cal < first[6]
    np.testing.assert_allclose(changed[before], base[before], atol=1e-15)


def test_monthly_rebalancing_matches_buy_and_hold_within_month():
    cal = pd.bdate_range("2021-01-01", "2021-03-31")
    rng = np.random.default_rng(1)
    r = pd.DataFrame(rng.normal(0, 0.01, (len(cal), 2)), index=cal, columns=["a", "b"])
    port, _ = bb.run_portfolio(r, pd.DataFrame({"a": 0.6, "b": 0.4}, index=cal))
    feb = cal.month == 2
    assert (1 + port[feb]).prod() == pytest.approx(0.6 * (1 + r["a"][feb]).prod() + 0.4 * (1 + r["b"][feb]).prod())


def test_target_weights_sum_to_one_and_follow_release_dates():
    cal = pd.bdate_range("2008-01-02", "2026-10-27")
    w, sleeves = bb.target_weights(cal)
    np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-9)
    changes = sleeves.diff().abs().sum(axis=1)
    days = set(changes.index[changes > 1e-9].strftime("%Y-%m-%d"))
    assert "2009-09-29" in days and "2009-03-31" not in days
    assert max(days) == "2024-07-24"


def test_kupiec_and_christoffersen():
    assert gv.kupiec(10, 1000, 0.01)[1] == pytest.approx(1.0)
    assert gv.kupiec(30, 1000, 0.01)[1] < 0.001
    clustered = np.zeros(1000, int)
    clustered[500:510] = 1
    spread_out = np.zeros(1000, int)
    spread_out[50::100] = 1
    assert gv.christoffersen(clustered)[1] < 0.001 < 0.05 < gv.christoffersen(spread_out)[1]


def test_toda_yamamoto_size_and_power():
    rng = np.random.default_rng(5)
    reject, found = 0, 0
    for _ in range(200):
        x = np.cumsum(rng.normal(size=300))
        noise = rng.normal(size=300)
        y = noise.copy()
        y[1:] += 0.3 * np.diff(x, prepend=0)[:-1]
        reject += toda_yamamoto(noise, x, 3)[1] < 0.05
        found += toda_yamamoto(y, x, 3)[1] < 0.05
    assert reject / 200 < 0.12
    assert found / 200 > 0.90


def test_bootstrap_block_length():
    idx = stationary_bootstrap_idx(100000, 6, np.random.default_rng(0))
    breaks = (np.diff(idx) % 100000 != 1).mean()
    assert 1 / breaks == pytest.approx(6, rel=0.05)


def test_hedge_parts_reconcile():
    b = pd.read_csv(RES / "xc_bridge.csv", index_col=0)["value"]
    assert b["carry_pct_pa"] + b["spot_offset_pct_pa"] + b["cost_pct_pa"] + b["balance_adjustment_pct_pa"] == pytest.approx(b["sum_of_daily_components_pct_pa"], abs=5e-4)
    assert abs(b["residual_pct_pa"]) < 0.01


def test_report_matches_tables():
    r = subprocess.run([sys.executable, str(ROOT / "make_report.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_links_and_figures_exist():
    for doc in [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]:
        for link in re.findall(r"\]\(([^)#]+)\)", doc.read_text(encoding="utf-8")):
            if not link.startswith("http"):
                assert (doc.parent / link).exists(), f"{doc.name}: {link}"
