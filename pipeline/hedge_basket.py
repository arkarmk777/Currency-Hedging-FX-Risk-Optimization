"""
hedge_basket.py -- currency-hedged versions of the replica (USD base) with 1-month forwards rolled monthly.

    python pipeline/hedge_basket.py            (after build_basket.py and decompose_basket.py)

Hedge mechanics (per non-USD currency c, hedge ratio h):
  * At each first observed monthly close, settle the outgoing forward and sell h times the currency weight
    times post-cost NAV at the new 1-month outright. Hold fixed foreign units until the next roll.
  * ledger.hedge_engine marks the forward using spot changes and linear accrual of forward points over
    scheduled weekdays. Returns use prior combined NAV, including outstanding forward marks.
  * Charge the full bid-ask spread at each roll. Cap it at 30 bp and assume 10 bp if unavailable.
    Carry valid 1M premiums and spreads for up to seven calendar days, then assume zero carry.
  * Forward sources: Datastream 1M outrights for all currencies but BRL. The TWD series (code 3436) is labelled
    "1WEEK FORWARD" by Datastream but carries rate type 1MFD and sits at the 1-month point of the curve (checked
    against the 2M, 3M, 6M and 12M points), so it is used unscaled. The CSOP A50 fund is a CNY asset: hedged with the
    onshore CNY 1M forward (code 3184). BRL has no forward on this account: its premium is built by covered interest
    parity using the latest available lagged Brazilian Selic target and lagged US 4-week Treasury bill as funding proxies.
    The BRL spread is assumed at 15 bp.
Outputs: data/results/hedge_daily.csv, hedge_yearly.csv, hedge_metrics.csv, hedge_pnl_by_currency_yearly.csv,
  hedge_carry_by_currency_yearly.csv, hedge_currency_summary.csv, hedge_forward_premium_monthly.csv,
  data/figures/BASKET_hedge_*.png; appended to docs/full_results.md
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_basket as bb                                   # noqa: E402
from build_basket import metrics, years_of                 # noqa: E402

WRDS, FIG, ROOT = bb.WRDS, bb.FIG, bb.ROOT
HEDGE_RATIOS = [0.0, 0.4, 1.0]
FWD_CODES = {"AUD": 2601, "CHF": 2532, "EUR": 2562, "GBP": 2539, "HKD": 2647, "INR": 3259, "JPY": 2544, "KRW": 3289,
             "MXN": 3322, "SEK": 2699, "SGD": 2710, "TWD": 3436, "CNY": 3184}       # 1M outrights
SPREAD_CAP, SPREAD_DEFAULT, BRL_SPREAD = 0.003, 0.001, 0.0015


def load_rates():
    r = pd.concat([pd.read_csv(WRDS / f, usecols=["exrateintcode", "exratedate", "midrate", "bidrate", "offerrate"])
                   for f in ("ds_fx_rates.csv", "ds_fx_rates_basket.csv")])
    r["exratedate"] = pd.to_datetime(r["exratedate"])
    return r


# Both the 1M and 3M Datastream instrument sets quote only these three
# currencies in USD per unit. The other outrights are units per USD.
USD_PER_UNIT = frozenset({"AUD", "EUR", "GBP"})
QUOTE_AGE = pd.Timedelta(days=7)


def _quotes(rates, code):
    q = rates.loc[rates["exrateintcode"] == code].drop_duplicates().set_index("exratedate").sort_index()
    if q.index.has_duplicates:
        raise ValueError(f"conflicting quotes for instrument {code}")
    return q


def _asof(values, cal, tolerance=QUOTE_AGE):
    """Measure age from the original valid observation, including weekends."""
    return values.dropna().sort_index().reindex(cal, method="ffill", tolerance=tolerance)


def series(rates, code, cal, col="midrate"):
    """One Datastream rate series, carried for up to seven calendar days."""
    s = _quotes(rates, code)[col].astype(float)
    return _asof(s[(s > 0) & np.isfinite(s)], cal)


def orient(fwd, spot_per_usd):
    """Return units per USD using the named spot currency and fixed instrument conventions."""
    currency = spot_per_usd.name
    if currency not in FWD_CODES:
        raise ValueError(f"unknown outright currency {currency}")
    return 1 / fwd if currency in USD_PER_UNIT else fwd


def brl_premium(cal):
    """Approximate one-month CIP using annual percentage rates, with assumed availability lags.

    The daily CDI extract contains conflicting observations for the same ID/date.
    Use the unambiguous monthly Selic target throughout. Its first-of-month labels
    become usable the following month. Delay US bills by one calendar day. These
    are timing assumptions, as the files have no publication or vintage timestamps.
    """
    p_m, p_u = WRDS / "brl_rates_monthly.csv", WRDS / "us_rates_daily.csv"
    if not (p_m.exists() and p_u.exists()):
        return None, "missing monthly Selic or US bill data"
    m = pd.read_csv(p_m, parse_dates=["perioddate"])
    selic = m[m["ecoseriesid"] == 139489].drop_duplicates().set_index("perioddate")["series_value"] / 100
    bills = pd.read_csv(p_u, parse_dates=["date"]).set_index("date")["tbill_4w"] / 100
    selic.index += pd.offsets.MonthBegin(1)
    bills.index += pd.Timedelta(days=1)
    if selic.index.has_duplicates or bills.index.has_duplicates:
        raise ValueError("duplicate availability dates in BRL funding proxies")
    # Policy decisions can skip a month. Expire even an unchanged target after a quarter.
    i_brl = _asof(selic, cal, pd.Timedelta(days=93))
    i_usd = _asof(bills, cal)
    prem = ((1 + i_usd) / (1 + i_brl)) ** (1 / 12) - 1
    return prem, "CIP proxy using next-month Selic availability and US 4-week bills lagged one day"


def build_premiums(cal, spot, rates, currencies):
    """Return premium and spread fractions, descriptive median spread (bp) and sources."""
    prem, spread_t, spread_bp, flags = {}, {}, {}, {}
    for c in currencies:
        if c in FWD_CODES:
            q = _quotes(rates, FWD_CODES[c])
            mid, bid, off = q["midrate"], q["bidrate"], q["offerrate"]
            mid = mid.where((mid > 0) & np.isfinite(mid))
            # Keep all three legs on the same quote date. A wide but valid market
            # pays the cap. Missing/crossed quotes use a recent spread or 10 bp.
            rel = ((off - bid) / mid).where((bid > 0) & (bid < off) & np.isfinite(off))
            spread_t[c] = _asof(rel, cal).clip(upper=SPREAD_CAP).fillna(SPREAD_DEFAULT)
            spread_bp[c] = float(spread_t[c].median() * 1e4)
            # Carry a complete premium, never recompute it from today's spot and a stale forward.
            p = spot[c] / orient(mid.reindex(cal), spot[c]) - 1
            prem[c] = _asof(p.where(p.abs() < 0.03), cal).fillna(0.0)
            flags[c] = "1M outright" + (" (Datastream label '1WEEK', quotes at the 1M point; unscaled)" if c == "TWD" else "") + (" onshore CNY" if c == "CNY" else "")
        elif c == "BRL":
            p, src = brl_premium(cal)
            if p is None:
                p = pd.Series(0.0, index=cal)
                src += ", zero carry assumed"
            prem[c] = p.where(p.abs() < 0.03).fillna(0.0)
            flags[c] = "no forward on WRDS; " + src
            spread_t[c] = pd.Series(BRL_SPREAD, index=cal)
            spread_bp[c] = BRL_SPREAD * 1e4
        else:
            raise SystemExit(f"no forward for {c}")
    return pd.DataFrame(prem), pd.DataFrame(spread_t), spread_bp, flags


def main():
    E = pd.read_csv(ROOT / "data" / "results" / "basket_currency_exposure_daily.csv", index_col=0, parse_dates=True) / 100
    daily = pd.read_csv(ROOT / "data" / "results" / "basket_daily.csv", index_col=0, parse_dates=True)
    unh = daily["replica"]
    cal = unh.index
    rates = load_rates()
    import decompose_basket as dc
    spot = dc.fx_per_usd(cal)                                 # units per USD, FRB-checked orientation
    assert spot.notna().all().all(), "spot has gaps"
    currencies = [c for c in E.columns if c != "USD"]
    prem, spread_t, spread_bp, flags = build_premiums(cal, spot, rates, currencies)
    for c, f in flags.items():
        print(f"  {c}: {f}")
    from ledger import hedge_engine
    rd = cal[~cal.to_period("M").duplicated()]
    s_usd = 1 / spot[currencies]
    yrs = years_of(cal)
    results, results_gross, pnl_by_cur, carry_by_cur, spotpnl_by_cur, cost_by_cur = {}, {}, {}, {}, {}, {}
    for h in HEDGE_RATIOS:
        ratios = pd.DataFrame(h, index=rd, columns=currencies)
        args = ratios, E[currencies], s_usd, prem, spread_t, cal
        inc, pnl, cost, carry = hedge_engine(*args, underlying=unh)
        results[h] = unh + inc
        results_gross[h] = unh + hedge_engine(*args, cost_mult=0., underlying=unh)[0]
        pnl_by_cur[h] = pnl
        carry_by_cur[h] = carry
        spotpnl_by_cur[h] = pnl - carry
        cost_by_cur[h] = cost
    rf = daily["CASH"]
    labels = {0.0: "Unhedged", 0.4: "40% hedged", 1.0: "100% hedged"}
    met = pd.DataFrame([metrics(results[h], rf, labels[h] + (" (net of costs)" if h > 0 else "")) for h in HEDGE_RATIOS]
                       + [metrics(results_gross[h], rf, labels[h] + " (gross)") for h in HEDGE_RATIOS if h > 0]).set_index("label")
    yr = pd.DataFrame({labels[h]: ((1 + results[h]).groupby(cal.year).prod() - 1) * 100 for h in HEDGE_RATIOS})
    yr["effect_40_pp"] = yr["40% hedged"] - yr["Unhedged"]
    yr["effect_100_pp"] = yr["100% hedged"] - yr["Unhedged"]
    yr["cost_40_pp"] = -cost_by_cur[0.4].sum(axis=1).groupby(cal.year).sum() * 100
    yr["cost_100_pp"] = -cost_by_cur[1.0].sum(axis=1).groupby(cal.year).sum() * 100
    yr["carry_100_pp"] = carry_by_cur[1.0].sum(axis=1).groupby(cal.year).sum() * 100
    yr["spot_offset_100_pp"] = spotpnl_by_cur[1.0].sum(axis=1).groupby(cal.year).sum() * 100
    for h, k in ((0.0, "vol_unhedged_pct"), (0.4, "vol_40_pct"), (1.0, "vol_100_pct")):
        yr[k] = results[h].groupby(cal.year).apply(lambda s: s.std() * np.sqrt(len(s) / max(years_of(s.index), 1e-9)) * 100)
    tot = pd.Series({labels[h]: ((1 + results[h]).prod() - 1) * 100 for h in HEDGE_RATIOS}, name="2008-2026 total")
    tot["effect_40_pp"] = tot["40% hedged"] - tot["Unhedged"]; tot["effect_100_pp"] = tot["100% hedged"] - tot["Unhedged"]
    tot["carry_100_pp"] = carry_by_cur[1.0].sum().sum() * 100; tot["spot_offset_100_pp"] = spotpnl_by_cur[1.0].sum().sum() * 100
    tot["cost_40_pp"] = -cost_by_cur[0.4].sum().sum() * 100; tot["cost_100_pp"] = -cost_by_cur[1.0].sum().sum() * 100
    yr = pd.concat([yr, tot.to_frame().T])
    cur_y = (pnl_by_cur[1.0].groupby(cal.year).sum() * 100); cur_y.loc["2008-2026 sum"] = pnl_by_cur[1.0].sum() * 100
    carry_y = (carry_by_cur[1.0].groupby(cal.year).sum() * 100); carry_y.loc["2008-2026 sum"] = carry_by_cur[1.0].sum() * 100
    cost = pd.DataFrame({"forward_source": pd.Series(flags), "median_1M_fwd_bid_ask_bp": pd.Series(spread_bp),
                         "avg_exposure_pct": E[currencies].mean() * 100,
                         "avg_annual_carry_pct_of_exposure": prem[currencies].mean() * 12 * 100,
                         "hedge_pnl_100_total_pp": pnl_by_cur[1.0].sum() * 100,
                         "cost_100_total_pp": -cost_by_cur[1.0].sum() * 100,
                         "cost_100_pct_per_year": -cost_by_cur[1.0].sum() / yrs * 100})

    out = pd.DataFrame({labels[h]: results[h] for h in HEDGE_RATIOS})
    out["hedge_pnl_100_gross"] = pnl_by_cur[1.0].sum(axis=1); out["carry_100"] = carry_by_cur[1.0].sum(axis=1); out["cost_100"] = cost_by_cur[1.0].sum(axis=1)
    out.to_csv(ROOT / "data" / "results" / "hedge_daily.csv", float_format="%.8f", date_format="%Y-%m-%d")
    yr.to_csv(ROOT / "data" / "results" / "hedge_yearly.csv", float_format="%.3f")
    met.to_csv(ROOT / "data" / "results" / "hedge_metrics.csv", float_format="%.4f")
    cur_y.to_csv(ROOT / "data" / "results" / "hedge_pnl_by_currency_yearly.csv", float_format="%.3f")
    carry_y.to_csv(ROOT / "data" / "results" / "hedge_carry_by_currency_yearly.csv", float_format="%.3f")
    cost.to_csv(ROOT / "data" / "results" / "hedge_currency_summary.csv", float_format="%.3f")
    prem.to_csv(ROOT / "data" / "results" / "hedge_forward_premium_monthly.csv", float_format="%.8f", date_format="%Y-%m-%d")

    nav = (1 + out[[labels[h] for h in HEDGE_RATIOS]]).cumprod() * 100
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for k in nav.columns:
        ax.plot(nav.index, nav[k], lw=1.3, label=k + (" (net)" if k != "Unhedged" else ""))
    ax.set_yscale("log"); ax.set_title("Replica, growth of 100 USD: unhedged vs 40% and 100% currency hedged, net of costs"); ax.legend(frameon=False); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "BASKET_hedge_growth.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    yy = yr.iloc[:-1][["carry_100_pp", "spot_offset_100_pp", "cost_100_pp"]]
    yy = yy.rename(columns={"carry_100_pp": "carry", "spot_offset_100_pp": "spot offset", "cost_100_pp": "transaction cost"})
    yy.plot.bar(ax=ax, stacked=True, width=.8, color=["#1baf7a", "#eb6834", "#898781"])
    ax.plot(range(len(yy)), yr.iloc[:-1]["effect_100_pp"], "k_", ms=18, mew=2, label="net effect of 100% hedge")
    ax.axhline(0, color="k", lw=.6); ax.set_title("Effect of a 100% hedge by year, percentage points"); ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.32)); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "BASKET_hedge_effect.png", dpi=150); plt.close(fig)

    md = ["", "## Currency hedging: 0%, 40% and 100% of non-USD exposure, 1-month forwards rolled monthly", "",
          "Hedge notionals reset at the close of the first trading day of each month to h x that day's currency exposure; the outgoing contract is marked "
          "to that close before the roll; forward points accrued linearly over the contract's trading days. Transaction cost: the full 1-month forward "
          "bid-ask spread (Datastream bid/offer, daily, capped at 30 bp; BRL 15 bp assumed) charged on the rolled notional every month. "
          "Forward sources per currency are in the summary table: TWD's Datastream series is labelled '1WEEK' but sits at the 1-month point and is used "
          "unscaled; the CSOP A50 fund is hedged as CNY with the onshore 1M forward; BRL carry is built by covered interest parity from a lagged Selic target "
          "and a prior US bill rate.", "",
          "### Metrics", "", met.T.to_markdown(), "",
          "### By year (%, and effects in percentage points)", "", yr.round(2).to_markdown(), "",
          "### 100% hedge: P&L by currency (pp of portfolio)", "", cur_y.round(2).to_markdown(), "",
          "### 100% hedge: carry (forward points) by currency (pp of portfolio)", "", carry_y.round(2).to_markdown(), "",
          "### Currency summary", "", cost.round(2).to_markdown(), ""]
    p = ROOT / "docs" / "full_results.md"
    txt = p.read_text(encoding="utf-8")
    cut = txt.find("\n## Currency hedging:")
    txt = (txt[:cut] if cut > 0 else txt) + "\n".join(md)
    p.write_text(txt, encoding="utf-8")
    pd.set_option("display.width", 230)
    print(met.T.to_string()); print(yr.round(2).to_string()); print(cost.round(2).to_string())


if __name__ == "__main__":
    sys.exit(main())
