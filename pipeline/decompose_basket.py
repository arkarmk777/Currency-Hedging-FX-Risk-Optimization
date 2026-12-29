"""
decompose_basket.py -- split the replica's USD return into local-market return and currency return.

    python pipeline/decompose_basket.py      (after build_basket.py)

For every part of every cell: r_usd from the USD total-return index; r_fx from the Datastream spot rate of the
cell's currency (oriented to units per USD with the Federal Reserve H.10 series as the sign check);
r_local = (1 + r_usd) / (1 + r_fx) - 1. Daily portfolio attribution with the realised weights:
  total = sum w r_usd = sum w r_local + sum w r_fx + sum w r_local r_fx  (local, currency, cross term).
Outputs: data/results/basket_attribution_daily.csv, basket_attribution_yearly.csv, basket_fx_by_currency_yearly.csv,
basket_local_by_sleeve_yearly.csv, data/figures/BASKET_attribution.png; appended to docs/full_results.md.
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
import build_basket as bb                                        # noqa: E402

WRDS, FIG, ROOT = bb.WRDS, bb.FIG, bb.ROOT
# currency of each part (the fund's base currency, not the listing: IBCI and IEAG are EUR funds quoted in London)
PART_CUR = {73995: "USD", 73987: "USD", 151139: "GBP", 147281: "EUR", 219286: "EUR", 150512: "CHF", 150383: "SEK",
            151498: "JPY", 74689: "AUD", 150360: "HKD", 264241: "CNY", 150345: "KRW", 74614: "TWD", 241891: "INR",
            150335: "SGD", 259944: "BRL", 7109: "MXN", 73958: "USD", 73617: "USD", 151275: "EUR", 210400: "EUR",
            302571: "JPY", 150787: "GBP", 73938: "USD", 150879: "GBP", 150780: "EUR", 136303: "USD", 73830: "USD",
            (38347, "INR"): "INR", (888, "BRL"): "BRL", (13697, "JPY"): "JPY"}
FRB_PER_USD = {"CHF": ("dexszus", False), "SEK": ("dexsdus", False), "GBP": ("dexusuk", True), "EUR": ("dexuseu", True),
               "AUD": ("dexusal", True), "HKD": ("dexhkus", False), "KRW": ("dexkous", False), "TWD": ("dextaus", False),
               "INR": ("dexinus", False), "SGD": ("dexsius", False), "JPY": ("dexjpus", False), "BRL": ("dexbzus", False),
               "MXN": ("dexmxus", False), "CNY": ("dexchus", False)}       # (column, column is USD-per-unit -> invert to get units per USD)
# Datastream SPOT instruments quoted in units of the named currency per USD.
# H.10 is a diagnostic only. Later returns cannot change an earlier instrument choice.
SPOT_CODES = {"GBP": 2428, "EUR": 2501, "CHF": 2449, "SEK": 3962, "JPY": 2538, "AUD": 2427, "HKD": 2434,
              "KRW": 2447, "TWD": 2450, "INR": 2435, "SGD": 2445, "BRL": 2754, "MXN": 2759, "CNY": 2430}


def fx_per_usd(cal):
    """Spot in units per USD. Reject missing observations older than seven calendar days."""
    rates = pd.concat([pd.read_csv(WRDS / f, usecols=["exrateintcode", "exratedate", "midrate"])
                       for f in ("ds_fx_rates.csv", "ds_fx_rates_basket.csv")])
    rates = rates.loc[rates["exrateintcode"].isin(SPOT_CODES.values())].copy()
    rates["exratedate"] = pd.to_datetime(rates["exratedate"])
    frb = pd.read_csv(WRDS / "frb_fx_daily.csv", parse_dates=["date"]).set_index("date")
    out = {}
    for cur, code in SPOT_CODES.items():
        s = rates[rates["exrateintcode"] == code].set_index("exratedate")["midrate"].sort_index()
        s = s[(s > 0) & np.isfinite(s)]
        if s.groupby(level=0).nunique().gt(1).any():
            raise ValueError(f"conflicting spot quotes for {cur}")
        s = s[~s.index.duplicated()]
        out[cur] = s.reindex(cal, method="ffill", tolerance=pd.Timedelta(days=7))
        if out[cur].isna().any():
            first = out[cur].index[out[cur].isna()][0]
            raise ValueError(f"missing or stale spot for {cur} on {first.date()}")
        col, inv = FRB_PER_USD[cur]
        ref = 1 / frb[col] if inv else frb[col]
        matched = pd.concat([s, ref], axis=1, join="inner").dropna()
        corr = np.log(matched).diff().corr().iloc[0, 1]
        level = (matched.iloc[:, 0] / matched.iloc[:, 1]).median()
        print(f"  FX {cur}: code {code}, corr with FRB {corr:.3f}, level ratio {level:.3f}")
    return pd.DataFrame(out)


def part_frames(etf, idx, cm, fx_raw, W, cal, r_fx_all):
    """Daily weighted contributions by part (columns = part tags): local, currency, cross and total USD return, plus part metadata
    (cell, currency, sleeve). r_fx_all: daily USD return of holding one unit of each currency, indexed like cal.
    Shared by decompose_basket (attribution) and optimal_hedge (per-currency local returns)."""
    rows_local, rows_fx, rows_cross, rows_total = {}, {}, {}, {}
    part_cur_rows = []
    for name, parts in bb.CELLS.items():
        for k_, (src, key, share, d0, d1) in enumerate(parts):
            if src == "etf":
                s = etf[key]
            elif src == "idx":
                s = bb.to_usd_index(idx[key[0]], key[1], fx_raw)
            else:
                s = bb.to_usd_index(cm[key[0]], key[1], fx_raw)
            s = s.dropna().reindex(cal).ffill()
            r_usd = s.pct_change().fillna(0.0)
            lo = pd.Timestamp(d0) if d0 else cal[0]
            hi = pd.Timestamp(d1) if d1 else cal[-1]
            active = (r_usd.index >= lo) & (r_usd.index <= hi)
            r_usd = r_usd.where(active, 0.0)
            cur = PART_CUR[key]
            r_fx = r_fx_all[cur].where(active, 0.0) if cur != "USD" else pd.Series(0.0, index=cal)
            r_loc = ((1 + r_usd) / (1 + r_fx) - 1).where(active, 0.0)
            w = (W[name].reindex(cal).fillna(0.0) * share).where(active, 0.0)
            tag = f"{name}|{cur}|{key if src == 'etf' else key[0]}|{k_}"
            rows_local[tag] = w * r_loc
            rows_fx[tag] = w * r_fx
            rows_cross[tag] = w * r_loc * r_fx
            rows_total[tag] = w * r_usd
            part_cur_rows.append((tag, name, cur, bb.SLEEVE_OF[name]))
    L, F, X, T = (pd.DataFrame(d).loc[bb.START:] for d in (rows_local, rows_fx, rows_cross, rows_total))
    meta = pd.DataFrame(part_cur_rows, columns=["tag", "cell", "currency", "sleeve"]).set_index("tag")
    return L, F, X, T, meta


def main():
    etf, idx, cm, fx_raw = bb.load()
    W = pd.read_csv(ROOT / "data" / "results" / "basket_weights_daily.csv", index_col=0, parse_dates=True)
    daily = pd.read_csv(ROOT / "data" / "results" / "basket_daily.csv", index_col=0, parse_dates=True)
    cal = etf.index[(etf.index >= pd.Timestamp(bb.START) - pd.Timedelta(days=10)) & (etf.index <= bb.END_CAP)]
    cal = cal[cal.dayofweek < 5]
    print("FX series (units per USD):")
    fx = fx_per_usd(cal)
    r_fx_all = (fx.shift(1) / fx - 1).fillna(0.0)                     # USD return of holding one unit of the currency
    L, F, X, T, meta = part_frames(etf, idx, cm, fx_raw, W, cal, r_fx_all)
    tot = pd.DataFrame({"total_usd": T.sum(axis=1), "local": L.sum(axis=1), "currency": F.sum(axis=1), "cross": X.sum(axis=1)})
    chk = (tot["total_usd"] - daily["replica"].reindex(tot.index)).abs().max()
    print(f"check: max |attribution total - portfolio return| = {chk:.2e}")
    tot.to_csv(ROOT / "data" / "results" / "basket_attribution_daily.csv", float_format="%.8f", date_format="%Y-%m-%d")

    # yearly, in percentage points (arithmetic sums of daily contributions) plus the compounded total for reference
    yr = tot.groupby(tot.index.year).sum() * 100
    yr["compounded_total_pct"] = ((1 + tot["total_usd"]).groupby(tot.index.year).prod() - 1) * 100
    yr["currency_share_of_abs_moves_pct"] = 100 * (F.sum(axis=1).abs().groupby(tot.index.year).sum() / T.sum(axis=1).abs().groupby(tot.index.year).sum())
    full = pd.Series({"total_usd": tot["total_usd"].sum() * 100, "local": tot["local"].sum() * 100, "currency": tot["currency"].sum() * 100,
                      "cross": tot["cross"].sum() * 100, "compounded_total_pct": ((1 + tot["total_usd"]).prod() - 1) * 100,
                      "currency_share_of_abs_moves_pct": np.nan}, name="2008-2026 sum")
    per_year = len(tot) / bb.years_of(tot.index)                      # observed days a year (about 261), as everywhere else
    ann = pd.Series({"total_usd": tot["total_usd"].mean() * per_year * 100, "local": tot["local"].mean() * per_year * 100,
                     "currency": tot["currency"].mean() * per_year * 100, "cross": tot["cross"].mean() * per_year * 100,
                     "compounded_total_pct": np.nan, "currency_share_of_abs_moves_pct": np.nan}, name="annualised (arith.)")
    yr = pd.concat([yr, full.to_frame().T, ann.to_frame().T])
    yr.to_csv(ROOT / "data" / "results" / "basket_attribution_yearly.csv", float_format="%.3f")
    fx_cur = (F.T.groupby(meta["currency"]).sum().T * 100)
    fx_cur_y = fx_cur.groupby(fx_cur.index.year).sum()
    fx_cur_y.loc["2008-2026 sum"] = fx_cur.sum()
    fx_cur_y.to_csv(ROOT / "data" / "results" / "basket_fx_by_currency_yearly.csv", float_format="%.3f")
    loc_sl = (L.T.groupby(meta["sleeve"]).sum().T * 100)
    loc_sl_y = loc_sl.groupby(loc_sl.index.year).sum()
    loc_sl_y.loc["2008-2026 sum"] = loc_sl.sum()
    loc_sl_y.to_csv(ROOT / "data" / "results" / "basket_local_by_sleeve_yearly.csv", float_format="%.3f")
    fx_sl = (F.T.groupby(meta["sleeve"]).sum().T * 100)
    fx_sl_y = fx_sl.groupby(fx_sl.index.year).sum()
    fx_sl_y.loc["2008-2026 sum"] = fx_sl.sum()
    fx_sl_y.to_csv(ROOT / "data" / "results" / "basket_fx_by_sleeve_yearly.csv", float_format="%.3f")
    # volatility view: daily local vs currency vs total
    vol = pd.DataFrame({"total": tot["total_usd"], "local": tot["local"], "currency": tot["currency"]})
    volstats = pd.Series({"ann_vol_total_pct": vol["total"].std() * np.sqrt(per_year) * 100, "ann_vol_local_pct": vol["local"].std() * np.sqrt(per_year) * 100,
                          "ann_vol_currency_pct": vol["currency"].std() * np.sqrt(per_year) * 100,
                          "corr_local_currency": vol["local"].corr(vol["currency"]),
                          "var_share_local_pct": 100 * vol["local"].var() / vol["total"].var(), "var_share_currency_pct": 100 * vol["currency"].var() / vol["total"].var(),
                          "var_share_2cov_pct": 100 * 2 * vol["local"].cov(vol["currency"]) / vol["total"].var(),
                          "avg_non_usd_weight_pct": 100 * (W.reindex(tot.index)[[c for c in W.columns if not c.endswith("USD") and c not in ("US", "CASH", "COMMOD")]].sum(axis=1)).mean()})
    volstats.to_csv(ROOT / "data" / "results" / "basket_attribution_vol.csv", float_format="%.4f")

    # figure
    fig, ax = plt.subplots(figsize=(10, 4.2))
    yy = yr.iloc[:-2][["local", "currency", "cross"]]
    yy.plot.bar(ax=ax, stacked=True, width=.8, color=["#2a78d6", "#eb6834", "#898781"])
    ax.plot(range(len(yy)), yr.iloc[:-2]["total_usd"], "k_", ms=18, mew=2, label="total (USD)")
    ax.axhline(0, color="k", lw=.6); ax.set_title("Replica return attribution by year, percentage points: local market vs currency"); ax.legend(frameon=False); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "BASKET_attribution.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    fx_cur_y.iloc[:-1].drop(columns=[c for c in fx_cur_y.columns if c == "USD"]).plot.bar(ax=ax, stacked=True, width=.8)
    ax.axhline(0, color="k", lw=.6); ax.set_title("Currency contribution by year and currency, percentage points of portfolio return"); ax.legend(ncol=4, fontsize=8, frameon=False); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "BASKET_fx_by_currency.png", dpi=150); plt.close(fig)

    md = ["", "## Attribution: local-market return vs currency return", "",
          "r_usd = (1 + r_local)(1 + r_fx) - 1 for every part; r_fx is the USD return of holding the part's currency (Datastream spot, FRB-checked). "
          "Contributions are weight-times-return summed over parts, in percentage points of portfolio return (arithmetic sums by year). "
          "IBCI and IEAG are treated as EUR funds although Datastream quotes their London lines; the CSOP A50 fund is treated as CNY. "
          "On a market's local holiday its USD index is carried forward while the spot moves, which produces offsetting local and currency "
          "returns of opposite sign on that day; this shifts the daily variance split by about half a point and the yearly tables by at most 0.6 pp (2008).", "",
          "### By year", "", yr.round(2).to_markdown(), "",
          "### Currency contribution by currency (pp)", "", fx_cur_y.round(2).to_markdown(), "",
          "### Local-market contribution by sleeve (pp)", "", loc_sl_y.round(2).to_markdown(), "",
          "### Currency contribution by sleeve (pp)", "", fx_sl_y.round(2).to_markdown(), "",
          "### Volatility decomposition (daily)", "", volstats.round(3).to_frame("value").to_markdown(), ""]
    p = ROOT / "docs" / "full_results.md"
    txt = p.read_text(encoding="utf-8")
    cut = txt.find("\n## Attribution: local-market return vs currency return")
    txt = (txt[:cut] if cut > 0 else txt) + "\n".join(md)
    p.write_text(txt, encoding="utf-8")
    pd.set_option("display.width", 220)
    print(yr.round(2).to_string()); print(fx_cur_y.round(2).to_string()); print(volstats.round(3).to_string())


if __name__ == "__main__":
    sys.exit(main())
