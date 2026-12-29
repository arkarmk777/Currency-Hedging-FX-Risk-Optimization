"""
build_basket.py -- the GIC public-market replica basket in USD, daily, 2008-01-02 to the last common date.

    python pipeline/build_basket.py

Inputs (all on disk after fetch_basket_wrds.py):
  data/wrds/ds_etf_dsf.csv          Datastream daily file: ri_usd (total-return index in USD) per infocode
  data/wrds/ds_index_values.csv     Datastream country indices (ri, local) for the pre-launch splices
  data/wrds/ds_cmdy_values.csv      commodity-module series (close_) incl. the JGB future index
  data/wrds/ds_fx_rates*.csv        Datastream spot: "X TO USD" = units of X per USD
  data/reference/REF_gic_public_mix_by_year.csv          sleeve weights (% at 31 March), applied from release date
  data/reference/REF_gic_equity_country_estimate.csv     country split of the equity sleeves

Method
  * Every cell is a USD total-return index. Foreign ETFs: Datastream ri_usd. Splices before an ETF's launch use the
    local index total-return series converted at the Datastream spot rate.
  * Within a sleeve, weights are fixed shares (documented in CELLS below); across sleeves, GIC's published mix applies
    from the report's actual release date (PUB_DATES; the 2008 mix is used from the start of the sample, a look-ahead
    to 23 Sep 2008; the 2024 asset mix is carried forward, because GIC no longer publishes a public-market split;
    the country split still updates from GIC's regional totals, from 31 July in 2025 and 2026).
  * Monthly rebalancing to target at each month-end; weights drift with returns inside the month.
  * Local holidays: the cell's index is carried forward (zero return) on days other markets trade.
Outputs: data/results/basket_daily.csv, basket_monthly.csv, basket_weights_daily.csv, basket_metrics.csv,
  basket_calendar_years.csv, basket_cells.csv, data/figures/BASKET_*.png, docs/full_results.md
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WRDS = ROOT / "data" / "wrds"
TAB = ROOT / "data" / "reference"
FIG = ROOT / "data" / "figures"
START, END_CAP = "2008-01-02", "2026-09-30"
# Vendor misprints removed on load (the price is carried over the day). XACT OMXS30: +13.2% on 5 May 2015, -14.3% the next
# day, while no other European cell moved.
BAD_PRINTS = [(150383, "2015-05-05")]

# ------------------------------------------------------------------ cell definitions
# Each cell: list of (source, id, weight, from_date, to_date). source 'etf' = ds_etf_dsf infocode (ri_usd);
# 'idx' = ds_index_values dsindexcode (ri, local, converted with fx currency); 'cmdy' = ds_cmdy_values comcode (close_, local).
CELLS = {
    # developed-market equities, by country bucket
    "US":      [("etf", 73995, 1.0, None, None)],                                            # VTI
    "UK":      [("etf", 151139, 1.0, None, None)],                                           # ISF
    "EZ":      [("etf", 147281, 1.0, None, "2010-01-18"), ("etf", 219286, 1.0, "2010-01-19", None)],   # EXW1 then CEU
    "OTHEU":   [("etf", 150512, 0.7, None, None), ("etf", 150383, 0.3, None, None)],         # SMI 70, OMXS30 30
    "JP":      [("etf", 151498, 1.0, None, None)],                                           # 1306 TOPIX
    "AUS":     [("etf", 74689, 1.0, None, None)],                                            # STW
    # emerging-market equities
    "CNHK":    [("etf", 150360, 1.0, None, "2012-12-31"), ("etf", 150360, 0.7, "2013-01-01", None), ("etf", 264241, 0.3, "2013-01-01", None)],  # 2800, + CSOP A50 from 2013
    "KR":      [("etf", 150345, 1.0, None, None)],                                           # KODEX 200
    "TW":      [("etf", 74614, 1.0, None, None)],                                            # 0050
    "OTHASIA": [("idx", (38347, "INR"), 0.75, None, "2009-11-08"), ("etf", 241891, 0.75, "2009-11-09", None), ("etf", 150335, 0.25, None, None)],  # Nifty idx -> NIFTYBEES; STI ETF
    "LATAM":   [("idx", (888, "BRL"), 0.8, None, "2008-12-01"), ("etf", 259944, 0.8, "2008-12-02", None), ("etf", 7109, 0.2, None, None)],        # Bovespa idx -> BOVA11; NAFTRAC
    # nominal bonds by currency (Global Aggregate-like shares; CNY folded into USD)
    "BOND_USD": [("etf", 73958, 1.0, None, None)],                                           # AGG
    "BOND_EUR": [("etf", 151275, 1.0, None, "2009-03-05"), ("etf", 210400, 1.0, "2009-03-06", None)],   # DBXN then IEAG
    "BOND_JPY": [("cmdy", (13697, "JPY"), 1.0, None, "2017-12-10"), ("etf", 302571, 1.0, "2017-12-11", None)],  # JGB future ER then 2510
    "BOND_GBP": [("etf", 150787, 1.0, None, None)],                                          # IGLT
    # inflation-linked
    "ILB_USD": [("etf", 73938, 1.0, None, None)],                                            # TIP
    "ILB_GBP": [("etf", 150879, 1.0, None, None)],                                           # INXG
    "ILB_EUR": [("etf", 150780, 1.0, None, None)],                                           # IBCI (London line, USD return)
    # cash and commodities
    "CASH":    [("etf", 136303, 1.0, None, None)],                                           # BIL
    "COMMOD":  [("etf", 73830, 1.0, None, None)],                                            # DBC
}
DM = ["US", "UK", "EZ", "OTHEU", "JP", "AUS"]
EM = ["CNHK", "KR", "TW", "OTHASIA", "LATAM"]
BOND_SHARES = {"BOND_USD": 0.55, "BOND_EUR": 0.25, "BOND_JPY": 0.15, "BOND_GBP": 0.05}
ILB_SHARES = {"ILB_USD": 0.5, "ILB_GBP": 0.3, "ILB_EUR": 0.2}
SLEEVE_OF = {**{c: "dm_equities" for c in DM}, **{c: "em_equities" for c in EM}, **{c: "nominal_bonds" for c in BOND_SHARES},
             **{c: "inflation_linked_bonds" for c in ILB_SHARES}, "CASH": "cash", "COMMOD": "commodities"}
FX_CODE = {"INR": 2435, "JPY": 2538, "BRL": 2754}        # "X TO USD": units of X per USD
# GIC report release dates (newsroom listing and press releases): the as-of-31-March mix becomes usable at the close of
# this day. The 2008 vintage is the first public one, so it is applied from the start of the sample (a documented
# look-ahead in year one only).
PUB_DATES = {2008: "2008-09-23", 2009: "2009-09-29", 2010: "2010-09-27", 2011: "2011-07-26", 2012: "2012-07-31",
             2013: "2013-07-31", 2014: "2014-08-04", 2015: "2015-07-29", 2016: "2016-07-28", 2017: "2017-07-10",
             2018: "2018-07-13", 2019: "2019-07-03", 2020: "2020-07-28", 2021: "2021-07-23", 2022: "2022-07-27",
             2023: "2023-07-26", 2024: "2024-07-24"}


def effective_date(y, cal):
    """First day on which the as-of-31-March-y mix applies."""
    if y <= 2008:
        return cal[0]
    return pd.Timestamp(PUB_DATES.get(y, f"{y}-07-31"))


def years_of(index):
    return (index[-1] - index[0]).days / 365.25


# ------------------------------------------------------------------ load
def load():
    dsf = pd.read_csv(WRDS / "ds_etf_dsf.csv", low_memory=False, usecols=["infocode", "marketdate", "ri_usd", "ri", "currency"])
    dsf["marketdate"] = pd.to_datetime(dsf["marketdate"])
    for code, day in BAD_PRINTS:
        dsf = dsf[~((dsf["infocode"] == code) & (dsf["marketdate"] == pd.Timestamp(day)))]
    etf = dsf.pivot_table(index="marketdate", columns="infocode", values="ri_usd").sort_index()
    idx = pd.read_csv(WRDS / "ds_index_values.csv", low_memory=False)
    idx["valuedate"] = pd.to_datetime(idx["valuedate"])
    idx = idx.pivot_table(index="valuedate", columns="dsindexcode", values="ri").sort_index()
    cm = pd.read_csv(WRDS / "ds_cmdy_values.csv", low_memory=False)
    cm["date_"] = pd.to_datetime(cm["date_"])
    cm = cm.pivot_table(index="date_", columns="comcode", values="close_").sort_index()
    fx = pd.concat([pd.read_csv(WRDS / f, usecols=["exrateintcode", "exratedate", "midrate"]) for f in ("ds_fx_rates.csv", "ds_fx_rates_basket.csv")])
    fx = fx[fx["exrateintcode"].isin(FX_CODE.values())]
    fx["exratedate"] = pd.to_datetime(fx["exratedate"])
    fx = fx.pivot_table(index="exratedate", columns="exrateintcode", values="midrate").sort_index()
    return etf, idx, cm, fx


def to_usd_index(local, cur, fx):
    """local total-return index / (units of cur per USD) -> USD index, on the local calendar."""
    rate = fx[FX_CODE[cur]].reindex(local.index, method="ffill")
    return local / rate


def cell_index(name, parts, etf, idx, cm, fx, cal):
    """Chain the parts into one USD total-return index on the union calendar, starting at 100."""
    comp = None
    for src, key, w, d0, d1 in parts:
        if src == "etf":
            s = etf[key]
        elif src == "idx":
            code, cur = key
            s = to_usd_index(idx[code], cur, fx)
        else:
            code, cur = key
            s = to_usd_index(cm[code], cur, fx)
        s = s.dropna()
        s = s.reindex(cal).ffill()
        r = s.pct_change().fillna(0.0)
        lo = pd.Timestamp(d0) if d0 else cal[0]
        hi = pd.Timestamp(d1) if d1 else cal[-1]
        r = r.where((r.index >= lo) & (r.index <= hi), 0.0)
        # first day of a part: the series may start after `lo`; before its first real value, return is zero (flagged below)
        first = s.first_valid_index()
        if first is not None and first > lo:
            print(f"  note: {name} part {src}:{key} starts {first.date()} > {lo.date()}; zero return until then")
        comp = (r * w) if comp is None else comp + r * w
    comp.iloc[0] = 0.0
    return 100 * (1 + comp).cumprod()


# ------------------------------------------------------------------ weights
def sleeve_weights(cal):
    mix = pd.read_csv(TAB / "REF_gic_public_mix_by_year.csv")
    mix = mix.set_index("as_of_31_march")[["dm_equities", "em_equities", "nominal_bonds", "inflation_linked_bonds", "cash", "commodities"]] / 100
    rows = {}
    for y, r in mix.iterrows():
        rows[effective_date(y, cal)] = r
    w = pd.DataFrame(rows).T.sort_index().reindex(cal, method="ffill")
    return w.div(w.sum(axis=1), axis=0)


def country_shares(cal):
    cs = pd.read_csv(TAB / "REF_gic_equity_country_estimate.csv")
    cs["bucket"] = cs["bucket"].str.upper()
    out = {}
    for grp, names in (("dm", DM), ("em", EM)):
        sub = cs[cs["bucket"].isin(names)].pivot_table(index="as_of_31_march", columns="bucket", values="share_of_total_equities_pct")[names]
        sub = sub.div(sub.sum(axis=1), axis=0)
        rows = {}
        for y, r in sub.iterrows():
            rows[effective_date(y, cal)] = r
        out[grp] = pd.DataFrame(rows).T.sort_index().reindex(cal, method="ffill")
    return out["dm"], out["em"]


def target_weights(cal):
    sw = sleeve_weights(cal)
    dm, em = country_shares(cal)
    t = pd.DataFrame(index=cal)
    for c in DM:
        t[c] = sw["dm_equities"] * dm[c]
    for c in EM:
        t[c] = sw["em_equities"] * em[c]
    for c, s in BOND_SHARES.items():
        t[c] = sw["nominal_bonds"] * s
    for c, s in ILB_SHARES.items():
        t[c] = sw["inflation_linked_bonds"] * s
    t["CASH"] = sw["cash"]
    t["COMMOD"] = sw["commodities"]
    assert np.allclose(t.sum(axis=1), 1.0, atol=1e-9)
    return t, sw


# ------------------------------------------------------------------ portfolio
def run_portfolio(rets, target):
    """Monthly rebalancing with intra-month drift. Returns (portfolio daily return, realised daily weights)."""
    cells = list(target.columns)
    w = target.iloc[0].values.copy()
    pr, W = [], []
    months = rets.index.to_period("M")
    for i, d in enumerate(rets.index):
        r = rets.loc[d, cells].values
        pr.append(float(np.dot(w, r)))
        W.append(w.copy())
        grown = w * (1 + r)
        w = grown / grown.sum()
        if i + 1 < len(rets.index) and months[i + 1] != months[i]:          # month-end: rebalance to target
            w = target.iloc[i + 1].values.copy()
    return pd.Series(pr, index=rets.index, name="portfolio"), pd.DataFrame(W, index=rets.index, columns=cells)


def metrics(r, rf=None, label=""):
    """Annualisation uses calendar time (days/365.25) and the observed number of observations per year, because the
    union trading calendar has about 261 weekdays a year, not 252. Sortino: annualised arithmetic excess return over
    the downside deviation (target 0). Monthly-based vol and Sharpe are also given: with closes spread across time
    zones, daily returns are positively autocorrelated and understate risk."""
    r = r.dropna()
    n = len(r); yrs = years_of(r.index); per_year = n / yrs
    g = (1 + r).prod()
    cagr = g ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(per_year)
    rfs = rf.reindex(r.index).fillna(0) if rf is not None else pd.Series(0.0, index=r.index)
    ex = r - rfs
    sharpe = ex.mean() / ex.std() * np.sqrt(per_year) if ex.std() > 0 else np.nan
    downside = np.sqrt((np.minimum(r, 0) ** 2).mean()) * np.sqrt(per_year)
    sortino = (ex.mean() * per_year) / downside if downside > 0 else np.nan
    nav = (1 + r).cumprod(); dd = nav / nav.cummax() - 1
    mdd = dd.min(); trough = dd.idxmin(); peak = nav.loc[:trough].idxmax()
    rec = nav.loc[trough:]; rec = rec[rec >= nav.loc[peak]]
    m = (1 + r).resample("ME").prod() - 1
    mrf = (1 + rfs).resample("ME").prod() - 1
    mex = m - mrf.reindex(m.index).fillna(0)
    return pd.Series({
        "label": label, "start": r.index[0].date(), "end": r.index[-1].date(), "years": round(yrs, 2), "obs_per_year": round(per_year, 1),
        "total_return_pct": 100 * (g - 1), "cagr_pct": 100 * cagr, "ann_vol_pct": 100 * vol,
        "sharpe_vs_tbill": sharpe, "sortino": sortino,
        "max_drawdown_pct": 100 * mdd, "dd_peak": peak.date(), "dd_trough": trough.date(),
        "dd_recovery": rec.index[0].date() if len(rec) else "not yet", "calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
        "best_day_pct": 100 * r.max(), "worst_day_pct": 100 * r.min(), "best_month_pct": 100 * m.max(), "worst_month_pct": 100 * m.min(),
        "pct_positive_months": 100 * (m > 0).mean(), "skew_daily": r.skew(), "excess_kurtosis_daily": r.kurt(),
        "var95_daily_pct": 100 * r.quantile(0.05), "cvar95_daily_pct": 100 * r[r <= r.quantile(0.05)].mean(),
        "var99_daily_pct": 100 * r.quantile(0.01), "monthly_vol_ann_pct": 100 * m.std() * np.sqrt(12),
        "monthly_sharpe": mex.mean() / mex.std() * np.sqrt(12) if mex.std() > 0 else np.nan,
    })


def main():
    print("loading ...")
    etf, idx, cm, fx = load()
    cal = etf.index[(etf.index >= pd.Timestamp(START) - pd.Timedelta(days=10)) & (etf.index <= END_CAP)]
    cal = cal[cal.dayofweek < 5]
    print("building cells ...")
    cells = pd.DataFrame({name: cell_index(name, parts, etf, idx, cm, fx, cal) for name, parts in CELLS.items()})
    cells = cells.loc[START:]
    end = cells.index[-1]
    rets = cells.pct_change().iloc[1:]
    target, sw = target_weights(rets.index)
    port, W = run_portfolio(rets, target)
    rf = rets["CASH"]

    # comparison lines
    eq_shares = target[DM + EM].div(target[DM + EM].sum(axis=1), axis=0)
    eq_only = (rets[DM + EM] * eq_shares).sum(axis=1)
    ref6535 = 0.65 * eq_only + 0.35 * rets["BOND_USD"]                 # 65/35, same equity composition, US Aggregate, daily rebalanced
    glob_bonds = sum(rets[c] * s_ for c, s_ in BOND_SHARES.items())
    ref6535g = 0.65 * eq_only + 0.35 * glob_bonds                      # 65/35, same equities, the basket's global-bond mix (unhedged)
    us6040 = 0.60 * rets["US"] + 0.40 * rets["BOND_USD"]

    lines = {"GIC public-market replica (monthly rebalanced)": port, "Reference Portfolio proxy 65/35": ref6535,
             "65/35 proxy with global bonds (unhedged)": ref6535g, "US 60/40 (VTI/AGG)": us6040, "Equity sleeve only": eq_only}
    met = pd.DataFrame([metrics(s, rf, k) for k, s in lines.items()]).set_index("label")
    cellmet = pd.DataFrame([metrics(rets[c], rf, c) for c in rets.columns]).set_index("label")
    cellmet["sleeve"] = [SLEEVE_OF[c] for c in cellmet.index]
    cellmet["avg_weight_pct"] = 100 * W.mean()

    # calendar years
    years = pd.DataFrame({k: (1 + s).groupby(s.index.year).prod() - 1 for k, s in lines.items()}) * 100
    years["replica_ann_vol_pct"] = port.groupby(port.index.year).std() * np.sqrt(len(port) / years_of(port.index)) * 100
    years["replica_max_dd_pct"] = port.groupby(port.index.year).apply(lambda s: ((1 + s).cumprod() / (1 + s).cumprod().cummax() - 1).min()) * 100
    years["n_days"] = port.groupby(port.index.year).size()
    # sleeve contribution to return (sum of w*r, by year)
    contrib = (W * rets).groupby(rets.index.year).sum()
    sleeve_contrib = contrib.T.groupby(SLEEVE_OF).sum().T * 100
    # currency effect: USD return vs local return of the same basket is not available for splices; skip here

    # save
    out = pd.concat([port.rename("replica"), ref6535.rename("ref_65_35"), ref6535g.rename("ref_65_35_global"), us6040.rename("us_60_40"), eq_only.rename("equity_sleeve"), rets], axis=1)
    out.to_csv(ROOT / "data" / "results" / "basket_daily.csv", float_format="%.8f", date_format="%Y-%m-%d")
    ((1 + out).resample("ME").prod() - 1).to_csv(ROOT / "data" / "results" / "basket_monthly.csv", float_format="%.6f", date_format="%Y-%m-%d")
    W.to_csv(ROOT / "data" / "results" / "basket_weights_daily.csv", float_format="%.6f", date_format="%Y-%m-%d")
    met.to_csv(ROOT / "data" / "results" / "basket_metrics.csv", float_format="%.4f")
    cellmet.to_csv(ROOT / "data" / "results" / "basket_cells.csv", float_format="%.4f")
    years.to_csv(ROOT / "data" / "results" / "basket_calendar_years.csv", float_format="%.2f")
    sleeve_contrib.to_csv(ROOT / "data" / "results" / "basket_sleeve_contribution.csv", float_format="%.3f")
    cells.to_csv(ROOT / "data" / "results" / "basket_cell_indices_usd.csv", float_format="%.4f", date_format="%Y-%m-%d")

    # figures
    FIG.mkdir(parents=True, exist_ok=True)
    nav = (1 + pd.concat(lines.values(), axis=1, keys=lines.keys())).cumprod() * 100
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for k in lines:
        ax.plot(nav.index, nav[k], lw=1.6 if "replica" in k else 1.1, label=k)
    ax.set_yscale("log"); ax.set_title("Growth of 100 USD, " + START + " to " + str(end.date())); ax.legend(frameon=False); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "BASKET_growth.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for k in ("GIC public-market replica (monthly rebalanced)", "Reference Portfolio proxy 65/35", "65/35 proxy with global bonds (unhedged)"):
        n_ = nav[k]; ax.plot(n_.index, 100 * (n_ / n_.cummax() - 1), lw=1.1, label=k)
    ax.set_title("Drawdown, %"); ax.legend(frameon=False); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(FIG / "BASKET_drawdown.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4))
    sw_m = sw.resample("ME").last()
    ax.stackplot(sw_m.index, [sw_m[c] * 100 for c in sw_m.columns], labels=sw_m.columns, alpha=.9)
    ax.set_title("Target sleeve weights, % (GIC public-market mix, applied from each report's publication)"); ax.legend(loc="upper left", ncol=3, frameon=False, fontsize=8); ax.set_ylim(0, 100)
    fig.tight_layout(); fig.savefig(FIG / "BASKET_weights.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    yy = years[["GIC public-market replica (monthly rebalanced)", "Reference Portfolio proxy 65/35"]]
    yy.plot.bar(ax=ax, width=.8); ax.set_title("Calendar-year returns, % (USD)"); ax.legend(frameon=False); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "BASKET_calendar.png", dpi=150); plt.close(fig)

    # report
    md = ["*Generated by the pipeline. Section labels such as A.4 or B.3 are step numbers. The conclusions are in report.md.*", "",
          f"# GIC public-market replica basket, USD, {START} to {end.date()}", "",
          "Daily total returns in USD. Sleeve weights are GIC's published public-market mix (private equity, real estate, absolute return dropped; "
          "cash 5 and commodities 3 assumed from 2013), applied from each report's release date, 2024 asset mix carried forward (country split updated from regional totals). "
          "Country split inside the equity sleeves from the geography estimate. Monthly rebalancing with intra-month drift. "
          "No hedging: foreign-currency assets carry their currency moves against the USD.", "",
          "## Headline metrics", "", met.T.to_markdown(), "",
          "Monthly-based volatility and Sharpe (rows monthly_vol_ann_pct, monthly_sharpe) are the preferred risk measures for this multi-time-zone basket.", "",
          "## Calendar years (%)", "", years.round(2).to_markdown(), "",
          "## Sleeve contribution to the replica's return by year (percentage points)", "", sleeve_contrib.round(2).to_markdown(), "",
          "## Cells (USD total return, each)", "", cellmet[["sleeve", "avg_weight_pct", "cagr_pct", "ann_vol_pct", "sharpe_vs_tbill", "max_drawdown_pct", "start"]].round(2).to_markdown(), "",
          "## Construction notes", "",
          "- Cells and splices: see docs/data_notes.md. EZ = EURO STOXX 50 ETF to Jan 2010 then MSCI EMU ETF; OTHASIA = 75% Nifty (index to Nov 2009) + 25% STI ETF; "
          "LATAM = 80% Bovespa (index to Dec 2008) + 20% NAFTRAC; CNHK = Tracker Fund, 30% CSOP A50 from 2013; OTHEU = 70% SMI + 30% OMXS30; "
          "BOND_EUR = Xtrackers Eurozone govt to Mar 2009 then iShares Euro Aggregate; BOND_JPY = Barclays JGB 10y future excess return (JPY) to Dec 2017 then NEXT FUNDS NOMURA-BPI ETF.",
          "- Bond currency shares fixed at USD 55 / EUR 25 / JPY 15 / GBP 5 (CNY folded into USD); inflation-linked USD 50 / GBP 30 / EUR 20.",
          "- Each year's mix applies from the close of the report's actual release date (23 Sep 2008, 29 Sep 2009, 27 Sep 2010, then July or early August from 2011); "
          "the 2008 weights are applied from 2 Jan 2008 although that report appeared in Sep 2008 (look-ahead in year one only).",
          "- Commodities are held at 3% from 2013 although GIC's post-2013 six-class scheme had no commodity line (commodities sit inside its real assets); the robustness block tests zero.",
          "- 'Reference Portfolio proxy 65/35' is 65% the same equity sleeve and 35% US Aggregate, daily rebalanced: a like-for-like comparator, not GIC's actual Reference Portfolio, "
          "which used global equity and bond indices. The global-bond version uses the basket's bond cells at the fixed currency shares, unhedged.",
          "- Annualisation uses calendar time and the observed observations per year (about 261 on the union calendar). Daily returns are positively autocorrelated "
          "because closes span time zones, so the monthly-based volatility and Sharpe are the better risk measures and are reported beside the daily ones.",
          f"- Sharpe uses the BIL T-bill ETF return as the risk-free rate. Sample: {len(port):,} trading days.", ""]
    (ROOT / "docs" / "full_results.md").write_text("\n".join(md), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(met.T.to_string())
    print(years.round(2).to_string())
    print(f"\nwritten: data/results/basket_*.csv, data/figures/BASKET_*.png, docs/full_results.md")


if __name__ == "__main__":
    sys.exit(main())
