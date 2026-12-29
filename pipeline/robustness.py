"""
robustness.py -- how much do the replica and hedging results depend on the choices made?

    python pipeline/robustness.py        (after build_basket, decompose_basket, hedge_basket, dynamic_hedge)

Blocks
  A  Hedge mechanics (static 50% and 100%): transaction cost x0 / x1 / x2; 1M monthly roll vs 3M quarterly roll;
     TWD premium from the 1M point vs the 3M forward / 3; BRL carry from CIP (base) vs zero, -4% and -12% a year.
  B  Rule parameters: carry band 0.25 / 0.5 / 1.0% a year; trend window 6 / 9 / 12 months and 12-month return sign;
     min-variance window 24 / 36 / 60 months; blend weights 50/50, 70/30, 30/70 (carry/trend). Net metrics and excess vs static 50%.
  C  Basket construction: bond currency shares (base 55/25/15/5, all-USD, 40/30/20/10); within-cell splits (base vs
     primary fund only); equity country split (GIC-geography estimate vs fixed market-cap proxy); GIC weight timing
     (actual release dates base, fixed 31 Jul, 31 Mar look-ahead, 31 Dec lag); commodities zero from 2013; rebalancing
     (monthly, quarterly, annual); start 2009 (no 2008 look-ahead).
     Unhedged and 100%-hedged metrics for each.
  D  Subperiods for all six rules: 2008-15, 2016-26, ex-2008, ex-2022, 2010-19.
  E  Rolling 60-month annualised benefit: 100% hedged - unhedged, static 50% - unhedged, carry - static 50%.
  F  Year-by-year rule ranking: how often each rule is best / worst.
A vectorised hedge engine is used here; it is validated against hedge_basket.py's loop (100% and 40% static) at the start.
Outputs: data/results/robust_*.csv, data/figures/BASKET_robust_*.png; appended to docs/full_results.md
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
import hedge_basket as hb                                    # noqa: E402
import decompose_basket as dc                                # noqa: E402
import dynamic_hedge as dh                                   # noqa: E402
from build_basket import metrics, years_of                  # noqa: E402

ROOT, FIG, WRDS = bb.ROOT, bb.FIG, bb.WRDS
FWD3M = {"AUD": 2603, "CHF": 2534, "EUR": 2564, "GBP": 2541, "HKD": 2649, "INR": 3262, "JPY": 2546, "KRW": 3319,
         "MXN": 3326, "SEK": 2701, "SGD": 2712, "TWD": 3439, "CNY": 3190}


# ------------------------------------------------------------------ vectorised hedge engine
def roll_days(cal, freq="M"):
    per = pd.Series(cal.to_period(freq), index=cal)
    return per.ne(per.shift()).values, per


from ledger import hedge_engine


def premium_3m(cal, spot, rates, currencies):
    out = {}
    for c in currencies:
        if c in FWD3M:
            f = hb.orient(hb._quotes(rates, FWD3M[c])["midrate"].reindex(cal), spot[c])
            p = (spot[c] / f - 1)
            out[c] = hb._asof(p.where(p.abs() < 0.08), cal).fillna(0.0)
        elif c == "BRL":
            p1, _ = hb.brl_premium(cal)                              # CIP monthly premium; 3M by compounding
            out[c] = ((1 + p1) ** 3 - 1) if p1 is not None else pd.Series(0.0, index=cal)
        else:
            out[c] = pd.Series(0.0, index=cal)
    return pd.DataFrame(out)


# ------------------------------------------------------------------ parameterised signals
def rule_ratios(kind, E, attr, cal, s_usd, prem, currencies, first, carry_band=0.005, trend_days=252, trend_mode="ma",
                mv_months=36, blend_w=0.5):
    ma = s_usd.rolling(trend_days, min_periods=int(trend_days * 0.5)).mean()
    ret12 = s_usd / s_usd.shift(trend_days) - 1
    m_loc = (1 + attr["local"]).resample("ME").prod() - 1
    m_fx = (1 + s_usd.pct_change().fillna(0)).resample("ME").prod() - 1
    out = pd.DataFrame(index=first, columns=currencies, dtype=float)
    for d in first:
        prev_m = dh.prev_month_end(d)
        for c in currencies:
            if kind == "static50":
                out.loc[d, c] = 0.5; continue
            if kind == "unhedged":
                out.loc[d, c] = 0.0; continue
            ann = prem.loc[d, c] * 12
            carry = 1.0 if ann > carry_band else (0.0 if ann < -carry_band else 0.5)
            if trend_mode == "ma":
                tr = 0.5 if np.isnan(ma.loc[d, c]) else (1.0 if s_usd.loc[d, c] < ma.loc[d, c] else 0.0)
            else:
                tr = 0.5 if np.isnan(ret12.loc[d, c]) else (1.0 if ret12.loc[d, c] < 0 else 0.0)
            if kind == "carry":
                out.loc[d, c] = carry
            elif kind == "trend":
                out.loc[d, c] = tr
            elif kind == "blend":
                out.loc[d, c] = blend_w * carry + (1 - blend_w) * tr
            elif kind == "minvar":
                hl = m_loc.loc[:prev_m].iloc[-mv_months:]; hf = m_fx[c].loc[:prev_m].iloc[-mv_months:]
                if len(hl) >= max(24, int(mv_months * 0.67)) and hf.var() > 0:
                    out.loc[d, c] = float(np.clip(1 + hl.cov(hf) / hf.var(), 0, 1))
                else:
                    out.loc[d, c] = 0.5
    return out


# ------------------------------------------------------------------ basket variants
MCAP_DM = {"US": 0.60, "UK": 0.07, "EZ": 0.12, "OTHEU": 0.07, "JP": 0.09, "AUS": 0.05}
MCAP_EM = {"CNHK": 0.35, "KR": 0.13, "TW": 0.15, "OTHASIA": 0.20, "LATAM": 0.17}
PRIMARY_ONLY = {
    "OTHEU": [("etf", 150512, 1.0, None, None)],
    "CNHK": [("etf", 150360, 1.0, None, None)],
    "OTHASIA": [("idx", (38347, "INR"), 1.0, None, "2009-11-08"), ("etf", 241891, 1.0, "2009-11-09", None)],
    "LATAM": [("idx", (888, "BRL"), 1.0, None, "2008-12-01"), ("etf", 259944, 1.0, "2008-12-02", None)],
}


def weights_variant(cal, bond_shares, ilb_shares, country_mode, month_day, no_commod_post2013=False):
    mix = pd.read_csv(bb.TAB / "REF_gic_public_mix_by_year.csv").set_index("as_of_31_march")
    mix = mix[["dm_equities", "em_equities", "nominal_bonds", "inflation_linked_bonds", "cash", "commodities"]] / 100
    if no_commod_post2013:                                     # fold the assumed 3 points back into nominal bonds
        late = mix.index >= 2013
        mix.loc[late, "nominal_bonds"] += mix.loc[late, "commodities"]; mix.loc[late, "commodities"] = 0.0
    def eff(y):
        if y == 2008:
            return cal[0]
        if month_day == "mar":
            return pd.Timestamp(f"{y}-03-31")
        if month_day == "dec":
            return pd.Timestamp(f"{y}-12-31")
        if month_day == "jul":
            return pd.Timestamp(f"{y}-07-31")
        return bb.effective_date(y, cal)                        # actual release dates (base)
    sw = pd.DataFrame({eff(y): r for y, r in mix.iterrows()}).T.sort_index().reindex(cal, method="ffill").bfill()
    sw = sw.div(sw.sum(axis=1), axis=0)
    if country_mode == "mcap":
        dm = pd.DataFrame({c: v for c, v in MCAP_DM.items()}, index=cal); em = pd.DataFrame({c: v for c, v in MCAP_EM.items()}, index=cal)
    else:
        cs = pd.read_csv(bb.TAB / "REF_gic_equity_country_estimate.csv"); cs["bucket"] = cs["bucket"].str.upper()
        parts = {}
        for grp, names in (("dm", bb.DM), ("em", bb.EM)):
            sub = cs[cs["bucket"].isin(names)].pivot_table(index="as_of_31_march", columns="bucket", values="share_of_total_equities_pct")[names]
            sub = sub.div(sub.sum(axis=1), axis=0)
            parts[grp] = pd.DataFrame({eff(y): r for y, r in sub.iterrows()}).T.sort_index().reindex(cal, method="ffill").bfill()
        dm, em = parts["dm"], parts["em"]
    t = pd.DataFrame(index=cal)
    for c in bb.DM:
        t[c] = sw["dm_equities"] * dm[c]
    for c in bb.EM:
        t[c] = sw["em_equities"] * em[c]
    for c, s in bond_shares.items():
        t[c] = sw["nominal_bonds"] * s
    for c, s in ilb_shares.items():
        t[c] = sw["inflation_linked_bonds"] * s
    t["CASH"] = sw["cash"]; t["COMMOD"] = sw["commodities"]
    t = t.div(t.sum(axis=1), axis=0)
    return t


def run_portfolio_freq(rets, target, freq="M"):
    cells = list(target.columns)
    w = target.iloc[0].values.copy()
    pr, W = [], []
    per = rets.index.to_period(freq)
    for i, d in enumerate(rets.index):
        r = rets.loc[d, cells].values
        pr.append(float(np.dot(w, r))); W.append(w.copy())
        grown = w * (1 + r); w = grown / grown.sum()
        if i + 1 < len(rets.index) and per[i + 1] != per[i]:
            w = target.iloc[i + 1].values.copy()
    return pd.Series(pr, index=rets.index), pd.DataFrame(W, index=rets.index, columns=cells)


def exposure_from_weights(W, cells):
    cal = W.index; cols = {}
    for name, parts in cells.items():
        for src, key, share, d0, d1 in parts:
            lo = pd.Timestamp(d0) if d0 else cal[0]; hi = pd.Timestamp(d1) if d1 else cal[-1]
            act = (cal >= lo) & (cal <= hi); cur = dc.PART_CUR[key]
            cols.setdefault(cur, pd.Series(0.0, index=cal)); cols[cur] = cols[cur] + (W[name] * share).where(act, 0.0)
    return pd.DataFrame(cols)


def build_variant(etf, idx, cm, fx_raw, cal_full, cells, bond_shares, ilb_shares, country_mode, month_day, freq, start, no_commod=False):
    cells_df = pd.DataFrame({n: bb.cell_index(n, p, etf, idx, cm, fx_raw, cal_full) for n, p in cells.items()}).loc[start:]
    rets = cells_df.pct_change().iloc[1:]
    target = weights_variant(rets.index, bond_shares, ilb_shares, country_mode, month_day, no_commod)
    port, W = run_portfolio_freq(rets, target, freq)
    return port, W, rets


# ------------------------------------------------------------------ main
def main():
    import io, contextlib
    E, daily, attr, cal, spot, prem, spread, currencies = dh.build_inputs()
    s_usd = 1 / spot[currencies]
    rf = daily["CASH"]
    unh = daily["replica"]
    first_mask, _ = roll_days(cal, "M"); first = cal[first_mask]
    rates = hb.load_rates()
    prem3 = premium_3m(cal, spot, rates, currencies)
    static = lambda h: pd.DataFrame(h, index=first, columns=currencies)
    md = ["", "## Robustness", ""]

    # ---- validation against saved static returns
    hd = pd.read_csv(ROOT / "data" / "results" / "hedge_daily.csv", index_col=0, parse_dates=True)
    for h, col in ((1.0, "100% hedged"), (0.4, "40% hedged")):
        net, *_ = hedge_engine(static(h), E[currencies], s_usd, prem, spread, cal, underlying=unh)
        diff = ((unh + net) - hd[col]).abs().max()
        assert diff <= 1e-7, diff
        print(f"engine check h={h}: max |computed - saved| = {diff:.2e}")
        md.append(f"Engine check, static {int(h*100)}%: max daily difference computed vs saved = {diff:.1e}.")
    md.append("")

    # ---- A. hedge mechanics
    rowsA = []
    def add(label, net, note=""):
        m = metrics(unh + net, rf, label); m["note"] = note
        m["gain_vs_unhedged_pp_pa"] = m["cagr_pct"] - metrics(unh, rf)["cagr_pct"]
        rowsA.append(m)
    base_unh = metrics(unh, rf, "Unhedged"); base_unh["note"] = ""; base_unh["gain_vs_unhedged_pp_pa"] = 0.0; rowsA.append(base_unh)
    for h in (0.5, 1.0):
        tag = f"{int(h*100)}%"
        for k in (0.0, 1.0, 2.0):
            net, *_ = hedge_engine(static(h), E[currencies], s_usd, prem, spread, cal, underlying=unh, cost_mult=k)
            add(f"{tag}, 1M, cost x{k:g}", net)
        net, *_ = hedge_engine(static(h), E[currencies], s_usd, prem3, spread, cal, underlying=unh, freq="Q")
        add(f"{tag}, 3M forwards, quarterly roll", net, "3M outrights; BRL CIP premium compounded to 3M; spread charged 4x a year")
        prem_twd = prem.copy(); prem_twd["TWD"] = prem3["TWD"] / 3
        net, *_ = hedge_engine(static(h), E[currencies], s_usd, prem_twd, spread, cal, underlying=unh)
        add(f"{tag}, TWD premium from 3M forward / 3", net, "check on the 1M point used in the base")
        for lbl, val in (("zero", 0.0), ("-4% a year", -0.04 / 12), ("-12% a year", -0.12 / 12)):
            prem_brl = prem.copy(); prem_brl["BRL"] = val
            net, *_ = hedge_engine(static(h), E[currencies], s_usd, prem_brl, spread, cal, underlying=unh)
            add(f"{tag}, BRL carry {lbl}", net, "base uses CIP from lagged Selic and US bill rates; BRL has no forward on WRDS")
    A = pd.DataFrame(rowsA).set_index("label")[["cagr_pct", "gain_vs_unhedged_pp_pa", "ann_vol_pct", "sharpe_vs_tbill", "max_drawdown_pct", "worst_month_pct", "note"]]
    A.to_csv(ROOT / "data" / "results" / "robust_A_mechanics.csv", float_format="%.3f")
    twd_cmp = pd.DataFrame({"TWD_1M_point_pct_pa": prem["TWD"] * 12 * 100, "TWD_from_3M_pct_pa": prem3["TWD"] / 3 * 12 * 100,
                            "BRL_CIP_pct_pa": prem["BRL"] * 12 * 100}).describe().loc[["mean", "50%", "std"]]
    md += ["### A. Hedge mechanics (static hedges)", "", A.round(2).to_markdown(), "",
           "Premium checks, % a year: " + ", ".join(f"{k}: mean {v['mean']:.2f} / median {v['50%']:.2f}" for k, v in twd_cmp.to_dict().items()), ""]

    # ---- B. rule parameters
    base50 = hedge_engine(static(0.5), E[currencies], s_usd, prem, spread, cal, underlying=unh)[0]
    m50 = metrics(unh + base50, rf)["cagr_pct"]
    rowsB = []
    grid = [("carry", dict(carry_band=0.0025), "carry band 0.25%"), ("carry", dict(carry_band=0.005), "carry band 0.5% (base)"),
            ("carry", dict(carry_band=0.01), "carry band 1.0%"),
            ("trend", dict(trend_days=126), "trend 6m MA"), ("trend", dict(trend_days=189), "trend 9m MA"), ("trend", dict(trend_days=252), "trend 12m MA (base)"),
            ("trend", dict(trend_days=252, trend_mode="ret"), "trend 12m return sign"),
            ("minvar", dict(mv_months=24), "minvar 24m"), ("minvar", dict(mv_months=36), "minvar 36m (base)"), ("minvar", dict(mv_months=60), "minvar 60m"),
            ("blend", dict(blend_w=0.5), "blend 50/50 (base)"), ("blend", dict(blend_w=0.7), "blend 70 carry / 30 trend"), ("blend", dict(blend_w=0.3), "blend 30 carry / 70 trend")]
    for kind, kw, label in grid:
        R = rule_ratios(kind, E, attr, cal, s_usd, prem, currencies, first, **kw)
        net, pnl, cost, _ = hedge_engine(R, E[currencies], s_usd, prem, spread, cal, underlying=unh)
        m = metrics(unh + net, rf, label)
        m["excess_vs_static50_pp_pa"] = m["cagr_pct"] - m50
        m["avg_ratio_pct"] = 100 * (R.mul(E.loc[first, currencies]).sum(axis=1) / E.loc[first, currencies].sum(axis=1)).mean()
        m["cost_pct_pa"] = cost.sum().sum() / years_of(cal) * 100
        rowsB.append(m)
    B = pd.DataFrame(rowsB).set_index("label")[["cagr_pct", "excess_vs_static50_pp_pa", "ann_vol_pct", "sharpe_vs_tbill", "max_drawdown_pct", "worst_month_pct", "avg_ratio_pct", "cost_pct_pa"]]
    B.to_csv(ROOT / "data" / "results" / "robust_B_rule_params.csv", float_format="%.3f")
    md += ["### B. Rule parameters (net of costs; excess vs static 50% in CAGR points)", "", B.round(2).to_markdown(), ""]

    # ---- C. basket construction
    etf, idx, cm, fx_raw = bb.load()
    cal_full = etf.index[(etf.index >= pd.Timestamp(bb.START) - pd.Timedelta(days=10)) & (etf.index <= bb.END_CAP)]
    cal_full = cal_full[cal_full.dayofweek < 5]
    variants = [
        ("Base (actual report dates)", dict(cells=bb.CELLS, bond=bb.BOND_SHARES, ilb=bb.ILB_SHARES, country="gic", md_="actual", freq="M", start=bb.START)),
        ("Weights from fixed 31 Jul", dict(cells=bb.CELLS, bond=bb.BOND_SHARES, ilb=bb.ILB_SHARES, country="gic", md_="jul", freq="M", start=bb.START)),
        ("Commodities 0 from 2013 (into bonds)", dict(cells=bb.CELLS, bond=bb.BOND_SHARES, ilb=bb.ILB_SHARES, country="gic", md_="actual", freq="M", start=bb.START, no_commod=True)),
        ("Bonds all USD", dict(cells=bb.CELLS, bond={"BOND_USD": 1.0, "BOND_EUR": 0, "BOND_JPY": 0, "BOND_GBP": 0}, ilb=bb.ILB_SHARES, country="gic", md_="actual", freq="M", start=bb.START)),
        ("Bonds 40/30/20/10", dict(cells=bb.CELLS, bond={"BOND_USD": .4, "BOND_EUR": .3, "BOND_JPY": .2, "BOND_GBP": .1}, ilb=bb.ILB_SHARES, country="gic", md_="actual", freq="M", start=bb.START)),
        ("Primary fund only per cell", dict(cells={**bb.CELLS, **PRIMARY_ONLY}, bond=bb.BOND_SHARES, ilb=bb.ILB_SHARES, country="gic", md_="actual", freq="M", start=bb.START)),
        ("Country split: fixed market-cap proxy", dict(cells=bb.CELLS, bond=bb.BOND_SHARES, ilb=bb.ILB_SHARES, country="mcap", md_="actual", freq="M", start=bb.START)),
        ("Weights from 31 Mar (look-ahead)", dict(cells=bb.CELLS, bond=bb.BOND_SHARES, ilb=bb.ILB_SHARES, country="gic", md_="mar", freq="M", start=bb.START)),
        ("Weights from 31 Dec (lagged)", dict(cells=bb.CELLS, bond=bb.BOND_SHARES, ilb=bb.ILB_SHARES, country="gic", md_="dec", freq="M", start=bb.START)),
        ("Quarterly rebalancing", dict(cells=bb.CELLS, bond=bb.BOND_SHARES, ilb=bb.ILB_SHARES, country="gic", md_="actual", freq="Q", start=bb.START)),
        ("Annual rebalancing", dict(cells=bb.CELLS, bond=bb.BOND_SHARES, ilb=bb.ILB_SHARES, country="gic", md_="actual", freq="Y", start=bb.START)),
        ("Start 2009 (drop 2008)", dict(cells=bb.CELLS, bond=bb.BOND_SHARES, ilb=bb.ILB_SHARES, country="gic", md_="actual", freq="M", start="2009-01-02")),
    ]
    rowsC = []
    for label, v in variants:
        with contextlib.redirect_stdout(io.StringIO()):
            port, W, rets = build_variant(etf, idx, cm, fx_raw, cal_full, v["cells"], v["bond"], v["ilb"], v["country"], v["md_"], v["freq"], v["start"], v.get("no_commod", False))
        Ev = exposure_from_weights(W, v["cells"])
        for c in currencies:
            if c not in Ev.columns:
                Ev[c] = 0.0
        calv = port.index
        fm, _ = roll_days(calv, "M"); fv = calv[fm]
        R = pd.DataFrame(1.0, index=fv, columns=currencies)
        net, *_ = hedge_engine(R, Ev[currencies].reindex(calv), s_usd.reindex(calv), prem.reindex(calv), spread.reindex(calv), calv, underlying=port)
        mu = metrics(port, rf, label); mh = metrics(port + net, rf, label)
        rowsC.append({"variant": label, "unhedged_cagr": mu["cagr_pct"], "unhedged_vol": mu["ann_vol_pct"], "unhedged_sharpe": mu["sharpe_vs_tbill"], "unhedged_mdd": mu["max_drawdown_pct"],
                      "hedged100_cagr": mh["cagr_pct"], "hedged100_vol": mh["ann_vol_pct"], "hedged100_sharpe": mh["sharpe_vs_tbill"], "hedged100_mdd": mh["max_drawdown_pct"],
                      "hedge_gain_pp_pa": mh["cagr_pct"] - mu["cagr_pct"], "vol_reduction_pp": mu["ann_vol_pct"] - mh["ann_vol_pct"],
                      "avg_non_usd_exposure_pct": 100 * (1 - Ev["USD"].mean()) if "USD" in Ev else np.nan})
    C = pd.DataFrame(rowsC).set_index("variant")
    C.to_csv(ROOT / "data" / "results" / "robust_C_construction.csv", float_format="%.3f")
    md += ["### C. Basket construction (unhedged and 100% hedged, 1M monthly, costs charged)", "", C.round(2).to_markdown(), ""]

    # ---- D. subperiods for the six rules
    dyn = pd.read_csv(ROOT / "data" / "results" / "dynamic_daily.csv", index_col=0, parse_dates=True)
    periods = {"2008-2015": ("2008", "2015"), "2016-2026": ("2016", "2026"), "ex-2008": None, "ex-2022": None, "2010-2019": ("2010", "2019")}
    rowsD = []
    for pname, rng in periods.items():
        for r in dh.RULES:
            s = dyn[r]
            if pname == "ex-2008":
                s = s[s.index.year != 2008]
            elif pname == "ex-2022":
                s = s[s.index.year != 2022]
            else:
                s = s.loc[rng[0]:rng[1]]
            m = metrics(s, rf, r)
            rowsD.append({"period": pname, "rule": r, "cagr_pct": m["cagr_pct"], "ann_vol_pct": m["ann_vol_pct"], "sharpe": m["sharpe_vs_tbill"], "max_dd_pct": m["max_drawdown_pct"]})
    D = pd.DataFrame(rowsD)
    Dp = D.pivot(index="rule", columns="period", values="cagr_pct").loc[dh.RULES]
    Ds = D.pivot(index="rule", columns="period", values="sharpe").loc[dh.RULES]
    D.to_csv(ROOT / "data" / "results" / "robust_D_subperiods.csv", index=False, float_format="%.3f")
    md += ["### D. Subperiods: annualised return by rule (%)", "", Dp.round(2).to_markdown(), "", "Sharpe by rule", "", Ds.round(2).to_markdown(), ""]

    # ---- E. rolling 60-month benefit
    M = (1 + dyn).resample("ME").prod() - 1
    hdm = (1 + hd).resample("ME").prod() - 1
    def roll_ann(x, w=60):
        return ((1 + x).rolling(w).apply(np.prod, raw=True) ** (12 / w) - 1) * 100
    roll = pd.DataFrame({"100% hedged - unhedged": roll_ann(hdm["100% hedged"]) - roll_ann(hdm["Unhedged"]),
                         "static 50% - unhedged": roll_ann(M["static50"]) - roll_ann(M["unhedged"]),
                         "carry - static 50%": roll_ann(M["carry"]) - roll_ann(M["static50"]),
                         "minvar - static 50%": roll_ann(M["minvar"]) - roll_ann(M["static50"])}).dropna()
    rollstats = pd.DataFrame({"mean_pp_pa": roll.mean(), "min": roll.min(), "max": roll.max(), "share_overlapping_windows_positive_pct": (roll > 0).mean() * 100})
    # non-overlapping 5-year blocks (only three or four exist): end-anchored and start-anchored
    def blocks(x, anchor):
        n5 = len(x) // 60
        xs = x.iloc[-n5 * 60:] if anchor == "end" else x.iloc[:n5 * 60]
        return [((1 + xs.iloc[k * 60:(k + 1) * 60]).prod() ** (12 / 60) - 1) * 100 for k in range(n5)]
    nb = {}
    for lbl, a, b in (("100% hedged - unhedged", hdm["100% hedged"], hdm["Unhedged"]), ("static 50% - unhedged", M["static50"], M["unhedged"]),
                      ("carry - static 50%", M["carry"], M["static50"]), ("minvar - static 50%", M["minvar"], M["static50"])):
        for anchor in ("end", "start"):
            da, db_ = blocks(a, anchor), blocks(b, anchor)
            nb[(lbl, anchor)] = [round(x - y, 2) for x, y in zip(da, db_)]
    nonover = pd.DataFrame({f"{k[0]} ({k[1]}-anchored)": pd.Series(v) for k, v in nb.items()}).T
    nonover.columns = [f"block_{i+1}" for i in nonover.columns]
    nonover["positive_blocks"] = (nonover > 0).sum(axis=1).astype(str) + "/" + nonover.notna().sum(axis=1).astype(str)
    nonover.to_csv(ROOT / "data" / "results" / "robust_E_nonoverlapping_blocks.csv")
    roll.to_csv(ROOT / "data" / "results" / "robust_E_rolling60m.csv", float_format="%.3f", date_format="%Y-%m-%d")
    rollstats.to_csv(ROOT / "data" / "results" / "robust_E_rolling60m_stats.csv", float_format="%.3f")
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for c in roll.columns:
        ax.plot(roll.index, roll[c], lw=1.2, label=c)
    ax.axhline(0, color="k", lw=.6); ax.set_title("Rolling 60-month annualised benefit, percentage points a year"); ax.legend(frameon=False); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "BASKET_robust_rolling.png", dpi=150); plt.close(fig)
    md += ["### E. Rolling 60-month annualised benefit (pp a year)", "", rollstats.round(2).to_markdown(), "",
           "The 167 rolling windows overlap heavily (about four independent five-year observations exist), so the share-positive column is descriptive. "
           "Non-overlapping five-year blocks, annualised pp:", "", nonover.to_markdown(), ""]

    # ---- F. year-by-year ranking
    yr = pd.DataFrame({r: ((1 + dyn[r]).groupby(dyn.index.year).prod() - 1) * 100 for r in dh.RULES})
    rank = yr.rank(axis=1, ascending=False)
    F = pd.DataFrame({"avg_rank": rank.mean(), "times_best": (rank == 1).sum(), "times_worst": (rank == len(dh.RULES)).sum(),
                      "years_beating_static50": (yr.gt(yr["static50"], axis=0)).sum()})
    F.to_csv(ROOT / "data" / "results" / "robust_F_year_ranks.csv", float_format="%.2f")
    md += ["### F. Year-by-year ranking of the six rules (19 years)", "", F.round(2).to_markdown(), ""]

    p = ROOT / "docs" / "full_results.md"
    txt = p.read_text(encoding="utf-8")
    cut = txt.find("\n## Robustness")
    txt = (txt[:cut] if cut > 0 else txt) + "\n".join(md)
    p.write_text(txt, encoding="utf-8")
    pd.set_option("display.width", 240)
    print(A.round(2).to_string()); print(B.round(2).to_string()); print(C.round(2).to_string()); print(Dp.round(2).to_string()); print(rollstats.round(2).to_string()); print(F.to_string())


if __name__ == "__main__":
    sys.exit(main())
