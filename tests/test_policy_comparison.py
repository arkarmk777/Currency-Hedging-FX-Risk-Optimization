"""Decision comparison on artificial returns, independent of licensed inputs."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import policy_comparison as policy  # noqa: E402


@pytest.fixture
def sample():
    months = pd.date_range("2012-01-31", "2019-12-31", freq="ME")
    currencies = ["EUR", "GBP", "JPY", "CHF"]
    rng = np.random.default_rng(4)
    fx = pd.DataFrame(rng.normal(0, .02, (len(months), 4)), index=months, columns=currencies)
    basket = .3 * fx.EUR + .10 * fx.JPY + .05 * fx.GBP
    rolls = pd.bdate_range("2018-01-01", "2019-12-31", freq="BMS")
    own = pd.DataFrame({"EUR": .15, "GBP": .1, "JPY": .1, "CHF": .09}, index=rolls)
    own.iloc[5:, 0] = .22
    return fx, basket, own


def test_training_and_refit_cutoffs(sample):
    fx, basket, own = sample
    original = policy.policy_ratios(own, basket, fx)
    # An April surprise cannot alter a hedge set at the first close of April.
    new = basket.copy()
    new.loc["2018-04-30":] = fx.CHF.loc["2018-04-30":]
    fitted = policy.policy_ratios(own, new, fx)
    for name in ("G3 fixed", "Selected three"):
        pd.testing.assert_frame_equal(original[name], fitted[name])
        np.testing.assert_allclose(fitted[name] * own, np.tile([.3, .05, .1, 0], (len(own), 1)), atol=1e-12)
    for name in ("G3 annual", "G3 capped"):
        pd.testing.assert_frame_equal(original[name].loc["2018"], fitted[name].loc["2018"])
    for name in ("G3 rolling", "EUR rolling"):
        pd.testing.assert_frame_equal(original[name].iloc[:4], fitted[name].iloc[:4])
        assert not np.allclose(original[name].iloc[4], fitted[name].iloc[4])
    annual = fitted["G3 annual"] * own
    assert not np.allclose(annual.iloc[11], annual.iloc[12])
    np.testing.assert_allclose(annual.groupby(annual.index.year).std(), 0, atol=1e-12)
    np.testing.assert_allclose(fitted["G3 capped"] * own, np.minimum(annual, own))
    np.testing.assert_allclose(fitted["G3 capped"].EUR.iloc[:12], 1.0)


def test_roll_day_mark_belongs_to_outgoing_contract():
    dates = pd.to_datetime(["2018-01-01", "2018-01-02", "2018-02-01", "2018-02-02"])
    gross = pd.DataFrame({"EUR": [0, -.1, -.05 / .9, -.12]}, index=dates)
    # The January contract loses 15% of its entry NAV through the February roll.
    # The new contract then loses 12% of its own (smaller) entry NAV.
    assert policy.peak_mark_loss(gross.EUR, gross) == pytest.approx(15.0)


def test_common_start_fee_and_stress(sample):
    fx, _, own = sample
    dates = pd.bdate_range("2012-01-02", "2019-12-31")
    rng = np.random.default_rng(9)
    spot = pd.DataFrame(np.exp(rng.normal(0, .006, (len(dates), 4)).cumsum(axis=0)),
                        index=dates, columns=fx.columns)
    e = own.reindex(dates).ffill().bfill()
    currency = (spot.pct_change() * e).sum(axis=1)
    portfolio = currency + rng.normal(.0002, .002, len(dates))
    table, daily = policy.evaluate(portfolio, portfolio * 0, e, spot, e * 0, e * 0 + .001, currency)
    assert daily.shape == (len(dates[dates.year >= 2018]), 9)
    first = daily.index[0]
    np.testing.assert_allclose(daily["Unhedged"], portfolio.loc[first:])
    for name, fraction in [("Full hedge", 1), ("Static 50%", .5)]:
        fee = .001 * fraction * e.loc[first].sum()
        assert daily[name].iloc[0] == pytest.approx((1 + portfolio.loc[first]) / (1 + fee) - 1)
        assert table.loc[name, "peak_notional_pct"] == pytest.approx(100 * fraction * own.sum(axis=1).max())
        assert table.loc[name, "g3_up5_worst_pct"] == pytest.approx(5 * (1 - fraction) * .35)
    assert table.loc["Unhedged", "cost_pct_pa"] == 0
    assert table.loc["G3 capped", "g3_up5_worst_pct"] >= 0
    assert (table.es99_daily_pct >= table.worst_day_pct).all()
