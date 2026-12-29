"""Portfolio-level identities independent of historical quotes."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from ledger import hedge_engine  # noqa: E402


def run_cash(dates, prices, *, freq="M", ratio=1.0, premium=0.0, spread=0.0):
    """One foreign cash asset with no local interest, held at a 100% weight."""
    spot = pd.DataFrame({"EUR": prices}, index=dates)
    exposure = spot * 0 + 1
    r = spot["EUR"].pct_change().fillna(0.0)
    net, gross, cost, carry = hedge_engine(
        exposure * ratio, exposure, spot, exposure * premium, exposure * spread, dates, freq, underlying=r
    )
    return (1 + r + net).cumprod(), gross, cost, carry


@pytest.mark.parametrize("path", [[1, 1.10, 1], [1, 1.10, 1.21], [1, .83, .91], [1, 1.01, 1]])
def test_full_hedge_keeps_cash_flat(path):
    dates = pd.to_datetime(["2021-01-04", "2021-01-29", "2021-02-01"])
    nav, *_ = run_cash(dates, path)
    np.testing.assert_allclose(nav, 1, atol=1e-14, rtol=0)


@pytest.mark.parametrize("freq, end", [("M", "2024-02-01"), ("Q", "2024-04-01")])
def test_partial_period_preserves_history(freq, end):
    cal = pd.bdate_range("2024-01-01", end)
    whole = run_cash(cal, 1.0, freq=freq, premium=.01, ratio=.2)
    partial = run_cash(cal[:10], 1.0, freq=freq, premium=.01, ratio=.2)
    for long, short in zip(whole, partial):
        np.testing.assert_allclose(long.iloc[:10], short, rtol=0, atol=1e-15)
    assert whole[0].iloc[-1] == pytest.approx(1.002)
    assert partial[0].iloc[-1] == pytest.approx(1 + .002 * 9 / (len(cal) - 1))


@pytest.mark.parametrize("ratio", [0, .4, 1, 1.5])
def test_terminal_wealth_includes_currency_carry_and_costs(ratio):
    dates = pd.to_datetime(["2024-01-02", "2024-01-19", "2024-02-01"])
    nav, *_ = run_cash(dates, [1, 1.17, 1.04], ratio=ratio, premium=.02, spread=.001)
    # The last date closes the first forward and pays for the subsequent roll.
    expected = (1.04 + ratio * (.02 - .04)) / (1 + ratio * .001) ** 2
    assert nav.iloc[-1] == pytest.approx(expected)


def test_explicit_dollar_ledger_with_cashflows():
    """Compare each close with a separate scalar book using foreign units and USD cash."""
    cal = pd.bdate_range("2023-12-06", "2024-03-18")
    rng = np.random.default_rng(2026)
    cols = ["CHF", "GBP"]
    spot = pd.DataFrame(np.exp(rng.normal(0, .012, (len(cal), 2)).cumsum(axis=0)), index=cal, columns=cols)
    E = pd.DataFrame({"CHF": .25, "GBP": .4}, index=cal)
    prices = pd.DataFrame({"CHF": -.003, "GBP": .001}, index=cal)
    spreads = pd.DataFrame({"CHF": .0002, "GBP": .0004}, index=cal)
    sizes = pd.DataFrame({"CHF": 1.35, "GBP": .5}, index=cal)
    r = pd.Series(rng.normal(0, .021, len(cal)), index=cal)
    net, gross, cost, carry = hedge_engine(sizes, E, spot, prices, spreads, cal, underlying=r)
    assets = 1.0
    previous = 1.0
    next_roll = cal[0]
    entry, life = None, None
    notional = units = basis = points = None
    mark = np.zeros(2)
    previous_carry = np.zeros(2)
    for i, day in enumerate(cal):
        assets *= 1 + r.iloc[i]
        s = spot.iloc[i].values
        if i:
            elapsed = len(pd.bdate_range(entry, day)) - 1
            earned = notional * points * elapsed / life
            marked = units * (basis - s) + earned
            np.testing.assert_allclose(previous * gross.iloc[i], marked - mark, atol=1e-13)
            np.testing.assert_allclose(previous * carry.iloc[i], earned - previous_carry, atol=1e-13)
            previous_carry = earned
            mark = marked
        charges = np.zeros(2)
        if day == next_roll:
            before_fee = assets + mark.sum()
            basis = s.copy()
            points = prices.iloc[i].values
            weights = sizes.iloc[i].values * E.iloc[i].values
            fees = spreads.iloc[i].values
            assets = before_fee / (1 + weights @ fees)
            notional = weights * assets
            units = notional / basis
            charges = notional * fees
            mark = np.zeros(2)
            previous_carry = np.zeros(2)
            entry = day
            next_roll = day + pd.offsets.BMonthBegin(1)
            life = len(pd.bdate_range(entry, next_roll)) - 1
        np.testing.assert_allclose(previous * cost.iloc[i], charges, atol=1e-13)
        wealth = assets + mark.sum()
        assert r.iloc[i] + net.iloc[i] == pytest.approx(wealth / previous - 1, abs=1e-13)
        previous = wealth


def test_bad_roll_inputs_are_rejected():
    dates = pd.bdate_range("2024-01-02", periods=3)
    with pytest.raises(ValueError, match="spread"):
        run_cash(dates, 1.0, spread=np.nan)
    with pytest.raises(ValueError, match="positive spot"):
        run_cash(dates, -1.0)
