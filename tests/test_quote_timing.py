"""Synthetic quotes only. Check that future observations cannot change earlier inputs."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import decompose_basket as dc  # noqa: E402
import hedge_basket as hb  # noqa: E402


def quotes(cal, mid, bid, offer):
    return pd.DataFrame({"exrateintcode": hb.FWD_CODES["EUR"], "exratedate": cal,
                         "midrate": mid, "bidrate": bid, "offerrate": offer})


def test_future_quotes_cannot_change_earlier_premiums_or_spreads():
    cal = pd.bdate_range("2024-04-01", periods=7)
    spot = pd.DataFrame({"EUR": 0.8}, index=cal)
    rates = quotes(cal, 1.26, 1.2599, 1.2601)
    rates.loc[0, "bidrate"] = np.nan
    before = hb.build_premiums(cal, spot, rates, ["EUR"])
    # Flip the majority of levels to the reciprocal convention and remove spreads.
    rates.loc[2:, ["midrate", "bidrate", "offerrate"]] = [0.8, np.nan, np.nan]
    after = hb.build_premiums(cal, spot, rates, ["EUR"])
    for a, b in zip(before[:2], after[:2]):
        pd.testing.assert_frame_equal(a.iloc[:2], b.iloc[:2])
    np.testing.assert_allclose(before[0].EUR.iloc[:2], 0.8 * 1.26 - 1)
    np.testing.assert_allclose(before[1].EUR.iloc[:2], [0.001, 0.0002 / 1.26])
    jpy = pd.Series(150.0, index=cal, name="JPY")
    pd.testing.assert_series_equal(hb.orient(jpy, jpy), jpy)


def test_missing_quote_uses_complete_past_observation_then_expires():
    cal = pd.to_datetime(["2024-01-02", "2024-01-09", "2024-01-10", "2024-01-11"])
    spot = pd.DataFrame({"EUR": [0.8, 0.81, 0.81, 0.81]}, index=cal)
    rates = quotes(cal, [1.26, np.nan, 5.0, 1.23],
                   [1.2599, 1.259, np.nan, 1.22], [1.2601, np.nan, np.nan, 1.24])
    premium, spread, *_ = hb.build_premiums(cal, spot, rates, ["EUR"])
    np.testing.assert_allclose(premium.EUR, [0.008, 0.008, 0.0, 0.81 * 1.23 - 1])
    np.testing.assert_allclose(spread.EUR, [0.0002 / 1.26, 0.0002 / 1.26, 0.001, 0.003])
    raw = hb.series(rates[:1], hb.FWD_CODES["EUR"], cal)
    assert raw.iloc[1] == 1.26 and pd.isna(raw.iloc[2])


def test_brl_proxy_respects_assumed_availability_and_expiry(tmp_path, monkeypatch):
    monkeypatch.setattr(hb, "WRDS", tmp_path)
    cal = pd.to_datetime(["2024-01-31", "2024-02-01", "2024-02-02", "2024-02-10", "2024-03-01", "2024-06-05"])
    selic = pd.DataFrame({"ecoseriesid": 139489, "perioddate": ["2024-01-01", "2024-01-01", "2024-02-01"],
                          "series_value": [10, 10, 12]})
    bills = pd.DataFrame({"date": ["2024-01-30", "2024-02-01", "2024-02-29", "2024-06-04"],
                          "tbill_4w": [4, 5, 5, 5]})
    selic.to_csv(tmp_path / "brl_rates_monthly.csv", index=False)
    bills.to_csv(tmp_path / "us_rates_daily.csv", index=False)
    premium, _ = hb.brl_premium(cal)
    assert premium.iloc[[0, 3, 5]].isna().all()
    np.testing.assert_allclose(premium.iloc[[1, 2, 4]], np.array([1.04 / 1.10, 1.05 / 1.10, 1.05 / 1.12]) ** (1 / 12) - 1)
    selic.loc[2, "series_value"] = 9
    selic.to_csv(tmp_path / "brl_rates_monthly.csv", index=False)
    revised, _ = hb.brl_premium(cal)
    pd.testing.assert_series_equal(premium.iloc[:4], revised.iloc[:4])
    assert premium.iloc[4] != revised.iloc[4]


def test_spot_has_no_leading_backfill_or_unbounded_carry(tmp_path, monkeypatch):
    monkeypatch.setattr(dc, "WRDS", tmp_path)
    monkeypatch.setattr(dc, "SPOT_CODES", {"EUR": 1})
    rates = pd.DataFrame({"exrateintcode": 1, "exratedate": ["2024-01-02", "2024-01-03", "2024-01-04"],
                          "midrate": [0.8, 0.81, 0.79]})
    rates.iloc[:2].to_csv(tmp_path / "ds_fx_rates.csv", index=False)
    rates.iloc[2:].to_csv(tmp_path / "ds_fx_rates_basket.csv", index=False)
    pd.DataFrame({"date": rates.exratedate, "dexuseu": 1 / rates.midrate}).to_csv(
        tmp_path / "frb_fx_daily.csv", index=False)
    assert dc.fx_per_usd(pd.to_datetime(["2024-01-11"])).EUR.iloc[0] == 0.79
    for date in ("2024-01-01", "2024-01-12"):
        with pytest.raises(ValueError, match="missing or stale"):
            dc.fx_per_usd(pd.to_datetime([date]))
