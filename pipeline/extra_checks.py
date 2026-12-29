"""
extra_checks.py -- the checks behind the report's corrections: G3 inference, a fixed-size G3 hedge out of sample, the
daily-to-monthly bridge, spread sensitivity, and the stability of the Fama, Granger, VaR and ranking results.

    python pipeline/extra_checks.py      (last step; reads what the other modules wrote)

Outputs: data/results/xc_*.csv
  xc_bridge.csv            why the monthly mean hedge gain is below the sum of the daily components
  xc_spread.csv            full hedge with no, half, full and uncapped bid-ask spreads; how often the 30 bp cap binds
  xc_g3_notionals.csv      rolling G3 notionals against own exposure
  xc_g3_inference.csv      G3 hedge against unhedged and against the full hedge: Newey-West and stationary bootstrap
  xc_g3_oos.csv            2018 onwards: G3 notionals fixed on 2008-2017 against rolling, own-exposure and full hedges
  xc_beta_by_holding.csv   which holdings produce the local-on-currency beta
  xc_fama_exclusions.csv   pooled Fama slope leaving out pegs and the synthetic real
  xc_toda_yamamoto.csv     lag-augmented Granger test of carry on the dollar factor, by lag and sample
  xc_var_exceptions.csv    dates of consecutive 99% VaR exceptions by policy
  xc_rank_stability.csv    TRAIN/TEST rank correlation leaving out one rule family at a time
"""
import contextlib
import io
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_basket as bb                                        # noqa: E402
import decompose_basket as dc                                    # noqa: E402
import dynamic_hedge as dh                                       # noqa: E402
import garch_var as gv                                           # noqa: E402
import hedge_basket as hb                                        # noqa: E402
import robustness as rb                                          # noqa: E402
from hedge_inference import stationary_bootstrap_idx             # noqa: E402

OUT = bb.ROOT / "data" / "results"
G3 = ["EUR", "JPY", "GBP"]
NBOOT, SEED, LAGS = 10000, 20261031, 6
EST_END, OOS = "2017-12-31", "2018-01-01"
FULL, ROLL, OWN = "100% of all 14 currencies", "Proxy hedge, rolling 36m: EUR + JPY + GBP", "EUR, JPY, GBP at 100% of own exposure"


def monthly(x):
    return (1 + x).resample("ME").prod() - 1


def toda_yamamoto(y, x, p, d_max=1):
    """Toda and Yamamoto (1995): VAR equation with p + d_max lags, Wald test on the first p lags of x only."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    L = p + d_max
    Z = np.column_stack([np.ones(len(y) - L)] + [y[L - k:len(y) - k] for k in range(1, L + 1)] + [x[L - k:len(x) - k] for k in range(1, L + 1)])
    res = sm.OLS(y[L:], Z).fit()
    R = np.zeros((p, Z.shape[1]))
    R[np.arange(p), 1 + L + np.arange(p)] = 1.0
    w = float(res.wald_test(R, use_f=False, scalar=True).statistic)
    return w, float(stats.chi2.sf(w, p)), int(res.nobs)


def compare(a, b, rng, label, nboot=NBOOT):
    """Monthly return of policy a minus policy b: Newey-West test and stationary-bootstrap 90% intervals."""
    a, b = a.values, b.values
    n = len(a)
    d = a - b
    res = sm.OLS(d, np.ones(n)).fit(cov_type="HAC", cov_kwds={"maxlags": LAGS})

    def cagr(x):
        return (np.prod(1 + x) ** (12 / len(x)) - 1) * 100
    idx = np.array([stationary_bootstrap_idx(n, 6, rng) for _ in range(nboot)])
    m = d[idx].mean(axis=1) * 1200
    c = 100 * (np.prod(1 + a[idx], axis=1) ** (12 / n) - np.prod(1 + b[idx], axis=1) ** (12 / n))
    v = a[idx].std(axis=1, ddof=1) / b[idx].std(axis=1, ddof=1)
    q = lambda x: np.percentile(x, [5, 95])                                          # noqa: E731
    return {"comparison": label, "n_months": n, "mean_diff_pct_pa": d.mean() * 1200, "nw_t": res.tvalues[0], "nw_p": res.pvalues[0],
            "mean_lo90": q(m)[0], "mean_hi90": q(m)[1], "cagr_diff_pp_pa": cagr(a) - cagr(b), "cagr_lo90": q(c)[0], "cagr_hi90": q(c)[1],
            "vol_ratio": a.std(ddof=1) / b.std(ddof=1), "vol_ratio_lo90": q(v)[0], "vol_ratio_hi90": q(v)[1]}


def main():
    warnings.filterwarnings("ignore")
    with contextlib.redirect_stdout(io.StringIO()):
        E_all, daily, attr, cal, spot, prem, spread, currencies = dh.build_inputs()
    E, s_usd, rf, unh = E_all[currencies], 1 / spot[currencies], daily["CASH"], daily["replica"]
    first = cal[rb.roll_days(cal, "M")[0]]
    yrs = bb.years_of(cal)
    ones = pd.DataFrame(1.0, index=first, columns=currencies)
    pol = pd.read_csv(OUT / "opt_policies_daily.csv", index_col=0, parse_dates=True)
    save = lambda df, name, **k: df.to_csv(OUT / name, float_format="%.4f", **k)       # noqa: E731

    # ---- bridge: the components are sums of daily P&L, the tested series is a difference of monthly compounded returns
    net, pnl, cost, carry = rb.hedge_engine(ones, E, s_usd, prem, spread, cal, underlying=unh)
    per = cal.to_period("M")
    n_m = per.nunique()
    balance = net - pnl.sum(axis=1) + cost.sum(axis=1)
    difference = (monthly(unh + net) - monthly(unh)).mean() * 1200
    s = pd.Series({"carry_pct_pa": carry.sum().sum() / n_m * 1200, "spot_offset_pct_pa": (pnl.sum().sum() - carry.sum().sum()) / n_m * 1200,
                   "cost_pct_pa": -cost.sum().sum() / n_m * 1200, "sum_of_daily_components_pct_pa": net.sum() / n_m * 1200,
                   "balance_adjustment_pct_pa": balance.sum() / n_m * 1200,
                   "compounding_across_days_pct_pa": difference - net.sum() / n_m * 1200,
                   "monthly_compounded_difference_pct_pa": (monthly(unh + net) - monthly(unh)).mean() * 1200,
                   "local_x_fx_cross_term_pct_pa": attr["cross"].sum() / n_m * 1200})
    s["residual_pct_pa"] = s["monthly_compounded_difference_pct_pa"] - sum(s[k] for k in ("carry_pct_pa", "spot_offset_pct_pa", "cost_pct_pa", "balance_adjustment_pct_pa", "compounding_across_days_pct_pa"))
    save(s.to_frame("value"), "xc_bridge.csv")

    # ---- spreads
    rates = hb.load_rates()
    raw = spread.copy()
    binds = {}
    for c in currencies:
        if c == "BRL":
            continue
        q = hb._quotes(rates, hb.FWD_CODES[c])
        mid, bid, off = (q[k] for k in ("midrate", "bidrate", "offerrate"))
        valid = (mid > 0) & (bid > 0) & (off > bid) & np.isfinite(mid) & np.isfinite(off)
        raw[c] = hb._asof(((off - bid) / mid).where(valid), cal).fillna(spread[c])
        binds[c] = int((raw.loc[first, c] > hb.SPREAD_CAP).sum())
    rows = []
    base = bb.metrics(unh, rf)["cagr_pct"]
    for lab, sp, k in (("no spread", spread, 0.0), ("half spread", spread, 0.5), ("full spread, 30 bp cap (base)", spread, 1.0), ("full spread, no cap", raw, 1.0),
                       ("double spread", spread, 2.0)):
        x, _, cst, _ = rb.hedge_engine(ones, E, s_usd, prem, sp, cal, underlying=unh, cost_mult=k)
        m = bb.metrics(unh + x, rf)
        rows.append({"case": lab, "cost_pct_pa": cst.sum().sum() / yrs * 100, "cagr_pct": m["cagr_pct"], "gain_vs_unhedged_pp_pa": m["cagr_pct"] - base,
                     "monthly_vol_pct": m["monthly_vol_ann_pct"], "krw_cost_total_pp": cst["KRW"].sum() * 100})
    S = pd.DataFrame(rows).set_index("case")
    S["krw_rolls_above_cap"], S["n_rolls"] = binds["KRW"], len(first)
    save(S, "xc_spread.csv")

    # ---- G3: size, inference, fixed notionals out of sample
    N3 = pd.read_csv(OUT / "opt_proxy_notionals_monthly.csv", index_col=0, parse_dates=True)
    own = E.loc[first, G3] * 100
    save(pd.DataFrame({"own_exposure_mean_pct": own.mean(), "rolling_notional_mean_pct": N3.mean(), "rolling_notional_min_pct": N3.min(),
                       "rolling_notional_max_pct": N3.max(), "mean_multiple_of_own": N3.mean() / own.mean(),
                       "latest_notional_pct": N3.iloc[-1], "latest_multiple_of_own": N3.iloc[-1] / own.iloc[-1]}), "xc_g3_notionals.csv")
    f_m = monthly(s_usd.pct_change().fillna(0.0))
    fit = sm.OLS(monthly(attr["currency"])[:EST_END], sm.add_constant(f_m[G3][:EST_END])).fit().params[G3].clip(lower=0)
    matched = pd.read_csv(OUT / "policy_daily.csv", index_col=0, parse_dates=True)
    fixed = matched["G3 fixed"]
    P = {"Unhedged": unh, "Full hedge, 14 currencies": pol[FULL], "G3, notionals fixed on 2008-2017": fixed, "G3, rolling notionals": pol[ROLL],
         "G3, own exposure": pol[OWN]}
    M = pd.DataFrame({k: monthly(v) for k, v in P.items()})
    rng = np.random.default_rng(SEED)
    u, fl, fx, rl, ow = P
    inf = [compare(M[rl], M[u], rng, "2008-2026: G3 rolling minus unhedged"), compare(M[rl], M[fl], rng, "2008-2026: G3 rolling minus full hedge"),
           compare(M[ow], M[u], rng, "2008-2026: G3 own exposure minus unhedged"),
           compare(monthly(matched["G3 fixed"]), monthly(matched["Unhedged"]), rng, "2018-2026: G3 fixed minus unhedged"),
           compare(monthly(matched["G3 fixed"]), monthly(matched["Full hedge"]), rng, "2018-2026: G3 fixed minus full hedge"),
           compare(monthly(matched["G3 fixed"]), monthly(matched["G3 rolling"]), rng, "2018-2026: G3 fixed minus G3 rolling")]
    save(pd.DataFrame(inf), "xc_g3_inference.csv", index=False)
    # Reuse identical paired resamples across policies. Inference is conditional on the fitted rules.
    m = monthly(matched)
    paired = [compare(m[c], m[base], np.random.default_rng(SEED), f"{c} minus {base}")
              for base in ("Unhedged", "Full hedge") for c in m if c not in ("Unhedged", base)]
    save(pd.DataFrame(paired), "policy_inference.csv", index=False)
    T = pd.read_csv(OUT / "policy_comparison.csv", index_col=0).loc[
        ["Unhedged", "Full hedge", "G3 fixed", "G3 rolling"]].copy()
    T.index = [u, fl, fx, rl]
    for col, name in (("ann_vol_pct", "share_of_full_daily_vol_cut_pct"), ("monthly_vol_ann_pct", "share_of_full_monthly_vol_cut_pct")):
        T[name] = 100 * (T.loc[u, col] - T[col]) / (T.loc[u, col] - T.loc[fl, col])
    for c in G3:
        T[f"fixed_{c}_notional_pct"] = np.nan
        T.loc[fx, f"fixed_{c}_notional_pct"] = 100 * fit[c]
    T.index.name = "policy"
    save(T, "xc_g3_oos.csv")

    # ---- which holdings make the local-on-currency beta
    with contextlib.redirect_stdout(io.StringIO()):
        etf, idx, cm, fx_raw = bb.load()
        W = pd.read_csv(OUT / "basket_weights_daily.csv", index_col=0, parse_dates=True)
        L, _, _, _, meta = dc.part_frames(etf, idx, cm, fx_raw, W, cal, (spot.shift(1) / spot - 1).fillna(0.0))
    wk = lambda x: x.resample("W-FRI").sum()                                           # noqa: E731
    x = wk(attr["currency"])
    rows = []
    for usd in (False, True):
        for sl in ("dm_equities", "em_equities", "nominal_bonds", "inflation_linked_bonds", "commodities", "cash"):
            tags = meta.index[(meta["sleeve"] == sl) & ((meta["currency"] == "USD") == usd)]
            if len(tags):
                y = wk(L[tags].sum(axis=1)).reindex(x.index)
                r = sm.OLS(y.values, sm.add_constant(x.values)).fit(cov_type="HAC", cov_kwds={"maxlags": LAGS})
                rows.append({"holdings": "USD assets" if usd else "non-USD assets", "sleeve": sl, "beta_contribution": r.params[1], "nw_t": r.tvalues[1]})
    save(pd.DataFrame(rows), "xc_beta_by_holding.csv", index=False)

    # ---- Fama exclusions
    F = pd.read_csv(OUT / "fp_panel_monthly.csv", parse_dates=["month"])
    rows = []
    for lab, drop in (("all 14", []), ("without HKD and CNY", ["HKD", "CNY"]), ("without BRL", ["BRL"])):
        for per_lab, sub in (("2008-2026", F), ("2016-2026", F[F["month"] > "2015-12-31"])):
            d = sub[~sub["currency"].isin(drop)]
            X = pd.concat([d[["p"]], pd.get_dummies(d["currency"]).astype(float)], axis=1)
            r = sm.OLS(d["ds"].values, X.values).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["month"])[0]})
            b, se = r.params[0], r.bse[0]
            rows.append({"currencies": lab, "sample": per_lab, "n_obs": len(d), "beta": b, "se_cluster_month": se,
                         "p_beta_1": 2 * stats.norm.sf(abs((b - 1) / se)), "p_beta_0": 2 * stats.norm.sf(abs(b / se))})
    save(pd.DataFrame(rows), "xc_fama_exclusions.csv", index=False)

    # ---- Toda-Yamamoto
    A = pd.read_csv(OUT / "it_aggregate_signals.csv", index_col=0, parse_dates=True).dropna(subset=["dollar", "carry_agg", "trend_agg"])
    rows = []
    for lab, a in (("full sample", A), ("from 2010", A["2010":])):
        for p in (3, 6, 9):
            w, pv, n = toda_yamamoto(a["dollar"], a["carry_agg"], p)
            rows.append({"sample": lab, "lags": p, "n_obs": n, "wald": w, "p_value": pv})
    save(pd.DataFrame(rows), "xc_toda_yamamoto.csv", index=False)

    # ---- VaR exceptions
    S_ = gv.load_series()
    paths = pd.read_csv(OUT / "var_paths_daily.csv", header=[0, 1], index_col=0, parse_dates=True)
    rows = []
    for c in S_.columns:
        v = paths[c]["garch_99"].reindex(S_.index)
        hit = (S_[c] < v) & v.notna()
        pairs = hit.index[hit & hit.shift(1, fill_value=False)]
        rows.append({"policy": c, "oos_start": S_.index[gv.START_OOS].date(), "oos_days": int(v.notna().sum()), "exceptions": int(hit.sum()),
                     "consecutive_pairs": len(pairs), "second_day_of_each_pair": "; ".join(str(d.date()) for d in pairs)})
    pd.DataFrame(rows).to_csv(OUT / "xc_var_exceptions.csv", index=False)

    # ---- rank stability
    V = pd.read_csv(OUT / "hr_variant_train_test.csv", index_col=0)
    V = V[V["rule"].isin(["carry", "trend", "minvar", "blend"])]
    rows = []
    for drop in (None, "carry", "trend", "minvar", "blend"):
        d = V if drop is None else V[V["rule"] != drop]
        rho, p = stats.spearmanr(d["train_sharpe"], d["test_sharpe"])
        rows.append({"left_out": drop or "none", "n_settings": len(d), "spearman_rho": rho, "p_value": p})
    save(pd.DataFrame(rows), "xc_rank_stability.csv", index=False)
    for f in sorted(OUT.glob("xc_*.csv")):
        print(f"\n== {f.name}\n{f.read_text()}")


if __name__ == "__main__":
    sys.exit(main())
