"""
optimal_hedge.py -- Part B.4: the optimal static hedge ratio per currency, and the factor hedge with one to three forwards.

    python pipeline/optimal_hedge.py      (after hedge_basket.py, dynamic_hedge.py and exposure_regressions.py)

1. Minimum-variance ratio per currency, h*_c = 1 + beta_c, from the monthly regression of the local return of the holdings in
   currency c on the USD return of that currency (Newey-West, 6 lags): 90% interval, t-tests of h* = 1 (full hedge optimal) and
   h* = 0 (no hedge optimal). The multivariate version (total local return on all 14 currencies) gives the unconstrained
   portfolio-level ratios and a joint F-test that local returns are unrelated to the currencies; because those ratios are
   extreme and unstable, the usable optimum is the constrained one, a bounded least-squares problem with every ratio in [0, 1].
2. The policies are priced with the same forward engine, costs and calendar as Parts B.1 and C: unhedged, 100% of all 14
   currencies, 50%, per-currency minimum variance (in sample), constrained minimum variance (in sample), both re-estimated on
   2008-2017 and applied from 2018 (out of sample), proxy hedges with one to three forwards (EUR; EUR+JPY; EUR+JPY+GBP) whose
   notionals come from a rolling 36-month regression of the currency component on the proxy currencies (no look-ahead), the
   same proxies with full-sample notionals, and the same three currencies hedged at 100% of their own exposure.
Outputs: data/results/opt_*.csv, data/figures/BASKET_opt_*.png, a section inserted into docs/full_results.md
before the dynamic-hedging section.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.optimize import lsq_linear
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_basket as bb                                        # noqa: E402
import decompose_basket as dc                                    # noqa: E402
import dynamic_hedge as dh                                       # noqa: E402
import robustness as rb                                          # noqa: E402
from build_basket import metrics, years_of                      # noqa: E402

ROOT, FIG = bb.ROOT, bb.FIG
LAGS = 6
EST_END = "2017-12-31"                                           # in-sample estimation window for the out-of-sample test
OOS_START = "2018-01-01"
WINDOW, MIN_OBS = 36, 24                                         # rolling proxy-hedge regressions, months
PROXY_SETS = {"EUR": ["EUR"], "EUR + JPY": ["EUR", "JPY"], "EUR + JPY + GBP": ["EUR", "JPY", "GBP"]}


def monthly(x):
    return (1 + x).resample("ME").prod() - 1


def hac(y, X):
    return sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": LAGS})


def per_currency_local(E, cal, spot, currencies):
    """Daily local return of the holdings in each currency (weighted contribution / exposure)."""
    etf, idx, cm, fx_raw = bb.load()
    W = pd.read_csv(ROOT / "data" / "results" / "basket_weights_daily.csv", index_col=0, parse_dates=True)
    r_fx_all = (spot.shift(1) / spot - 1).fillna(0.0)
    L, F, X, T, meta = dc.part_frames(etf, idx, cm, fx_raw, W, cal, r_fx_all)
    Lc = L.T.groupby(meta["currency"]).sum().T.reindex(cal).fillna(0.0)
    Ec = E.reindex(cal)
    rl = pd.DataFrame({c: (Lc[c] / Ec[c].where(Ec[c] > 1e-6)) for c in currencies})
    return rl


def univariate_ratios(rl_m, f_m, E_m, currencies, end=None):
    rows = []
    for c in currencies:
        d = pd.concat([rl_m[c], f_m[c]], axis=1).dropna()
        if end:
            d = d.loc[:end]
        d = d[E_m[c].reindex(d.index) > 1e-6]
        res = hac(d.iloc[:, 0], d.iloc[:, 1].to_frame("f"))
        b, se = res.params["f"], res.bse["f"]
        df = res.df_resid
        rows.append({"currency": c, "n_months": int(res.nobs), "beta": b, "hac_se": se, "corr": d.iloc[:, 0].corr(d.iloc[:, 1]),
                     "h_star": 1 + b, "h_lo90": 1 + b - 1.645 * se, "h_hi90": 1 + b + 1.645 * se,
                     "t_h1": b / se, "p_h1": 2 * (1 - stats.t.cdf(abs(b / se), df)),
                     "t_h0": (b + 1) / se, "p_h0": 2 * (1 - stats.t.cdf(abs((b + 1) / se), df)),
                     "h_clipped": float(np.clip(1 + b, 0, 1))})
    return pd.DataFrame(rows).set_index("currency")


def multivariate_ratios(loc_m, f_m, wbar, currencies, end=None):
    d = pd.concat([loc_m.rename("L"), f_m[currencies]], axis=1).dropna()
    if end:
        d = d.loc[:end]
    res = hac(d["L"], d[currencies])
    ols = sm.OLS(d["L"], sm.add_constant(d[currencies])).fit()
    beta = res.params[currencies]
    h_unc = 1 + beta / wbar[currencies]
    # constrained: minimise Var(L + sum_c n_c f_c) over n_c in [0, wbar_c]  <=>  h_c = 1 - n_c / wbar_c in [0, 1]
    Fc = d[currencies] - d[currencies].mean()
    y = -(d["L"] - d["L"].mean())
    sol = lsq_linear(Fc.values, y.values, bounds=(np.zeros(len(currencies)), wbar[currencies].values))
    n_opt = pd.Series(sol.x, index=currencies)
    h_qp = 1 - n_opt / wbar[currencies]
    var_unh = (d["L"] + (d[currencies] * wbar[currencies]).sum(axis=1)).var()
    var_full = d["L"].var()
    var_qp = (d["L"] + (d[currencies] * n_opt).sum(axis=1)).var()
    var_unc = (d["L"] - (d[currencies] * beta).sum(axis=1)).var()
    tests = pd.Series({"n_months": int(res.nobs), "r2": ols.rsquared, "F_all_beta_zero": ols.fvalue, "F_p": ols.f_pvalue,
                       "wald_hac_chi2": float(res.wald_test(np.eye(len(currencies) + 1)[1:], scalar=True).statistic),
                       "wald_hac_p": float(res.wald_test(np.eye(len(currencies) + 1)[1:], scalar=True).pvalue),
                       "monthly_var_unhedged_x1e4": 1e4 * var_unh, "monthly_var_full_hedge_x1e4": 1e4 * var_full,
                       "monthly_var_constrained_x1e4": 1e4 * var_qp, "monthly_var_unconstrained_x1e4": 1e4 * var_unc,
                       "vol_cut_full_vs_unhedged_pct": 100 * (1 - np.sqrt(var_full / var_unh)),
                       "vol_cut_constrained_vs_unhedged_pct": 100 * (1 - np.sqrt(var_qp / var_unh)),
                       "vol_cut_unconstrained_vs_unhedged_pct": 100 * (1 - np.sqrt(var_unc / var_unh))})
    return beta, h_unc, h_qp, tests


def training_fit(loc_m, f_m, exposures, currencies, end):
    """Estimate both the bounds and the regression on the same historical window."""
    weights = exposures.loc[:end, currencies].mean()
    result = multivariate_ratios(loc_m, f_m, weights, currencies, end=end)
    return weights, result[2]


def proxy_notionals(fxc_m, f_m, cols, end):
    """Notionals (fraction of portfolio) from the regression of the currency component on the proxy currencies, data to `end`."""
    d = pd.concat([fxc_m.rename("c"), f_m[cols]], axis=1).dropna().loc[:end]
    if len(d) < MIN_OBS:
        return None
    res = sm.OLS(d["c"], sm.add_constant(d[cols])).fit()
    return res.params[cols].clip(lower=0.0)


def main():
    E_all, daily, attr, cal, spot, prem, spread, currencies = dh.build_inputs()
    E = E_all[currencies]
    s_usd = 1 / spot[currencies]
    rf = daily["CASH"]
    is_roll, per = rb.roll_days(cal, "M")
    rd = cal[is_roll]
    print("per-currency local returns ...")
    rl = per_currency_local(E, cal, spot, currencies)
    rl_m = monthly(rl)
    f_m = monthly(s_usd.pct_change().fillna(0.0))
    E_m = E.resample("ME").mean()
    loc_m = monthly(attr["local"])
    fxc_m = monthly(attr["currency"])
    wbar = E.mean()

    # ---- 1. optimal static ratios
    uni = univariate_ratios(rl_m, f_m, E_m, currencies)
    beta_mv, h_unc, h_qp, tests = multivariate_ratios(loc_m, f_m, wbar, currencies)
    uni["avg_exposure_pct"] = 100 * wbar[currencies]
    uni["beta_multivariate_pct"] = 100 * beta_mv
    uni["h_unconstrained_multivariate"] = h_unc
    uni["h_constrained_qp"] = h_qp
    dyn = pd.read_csv(ROOT / "data" / "results" / "dynamic_avg_ratio_by_currency.csv", index_col=0)
    uni["dynamic_minvar_avg_ratio_pct"] = dyn.loc["minvar"].reindex(uni.index) if "minvar" in dyn.index else np.nan
    uni_is = univariate_ratios(rl_m, f_m, E_m, currencies, end=EST_END)
    w_train, h_qp_is = training_fit(loc_m, f_m, E, currencies, EST_END)
    uni["h_clipped_est_2008_2017"] = uni_is["h_clipped"]
    uni["h_constrained_qp_est_2008_2017"] = h_qp_is
    agg = pd.Series({"uni_clipped": (uni["h_clipped"] * wbar).sum() / wbar.sum(), "qp": (h_qp * wbar).sum() / wbar.sum(),
                     "uni_clipped_is": (uni_is["h_clipped"] * w_train).sum() / w_train.sum(), "qp_is": (h_qp_is * w_train).sum() / w_train.sum()})

    # ---- 2. price the policies
    def const_ratios(h):
        return pd.DataFrame({c: float(h[c]) if not np.isscalar(h) else float(h) for c in currencies}, index=rd)
    pols = {"Unhedged": None, "100% of all 14 currencies": const_ratios(1.0), "Static 50%": const_ratios(0.5),
            "Min-variance per currency (in sample)": const_ratios(uni["h_clipped"]),
            "Min-variance constrained, all currencies (in sample)": const_ratios(h_qp),
            "Min-variance per currency, estimated 2008-2017": const_ratios(uni_is["h_clipped"]),
            "Min-variance constrained, estimated 2008-2017": const_ratios(h_qp_is)}
    # proxy hedges: rolling notionals (no look-ahead) and full-sample notionals
    notional_hist = {}
    for name, cols in PROXY_SETS.items():
        R = pd.DataFrame(0.0, index=rd, columns=currencies)
        hist = []
        for d in rd:
            prev_m = dh.prev_month_end(d)
            n = proxy_notionals(fxc_m.loc[:prev_m].iloc[-WINDOW:], f_m, cols, prev_m)
            if n is None:
                n = E.loc[d, cols]                                       # not enough history: hedge own exposure
            for c in cols:
                R.loc[d, c] = n[c] / E.loc[d, c] if E.loc[d, c] > 1e-6 else 0.0
            hist.append(n.rename(d))
        pols[f"Proxy hedge, rolling 36m: {name}"] = R
        notional_hist[name] = pd.DataFrame(hist)
        n_full = proxy_notionals(fxc_m, f_m, cols, fxc_m.index[-1])
        Rf = pd.DataFrame(0.0, index=rd, columns=currencies)
        for c in cols:
            Rf[c] = (n_full[c] / E.loc[rd, c].where(E.loc[rd, c] > 1e-6)).fillna(0.0)
        pols[f"Proxy hedge, full-sample notionals: {name}"] = Rf
    own3 = pd.DataFrame(0.0, index=rd, columns=currencies); own3[["EUR", "JPY", "GBP"]] = 1.0
    pols["EUR, JPY, GBP at 100% of own exposure"] = own3

    unh = daily["replica"]
    nets, info = {}, []
    for name, R in pols.items():
        if R is None:
            nets[name] = unh; info.append({"policy": name, "n_forwards": 0, "avg_hedge_ratio_pct": 0.0, "cost_pct_pa": 0.0, "carry_pct_pa": 0.0, "spot_offset_pct_pa": 0.0}); continue
        net, pnl, cost, carry = rb.hedge_engine(R, E, s_usd, prem, spread, cal, underlying=unh)
        nets[name] = unh + net
        notional = (R * E.loc[rd, currencies]).sum(axis=1)
        yrs = years_of(cal)
        info.append({"policy": name, "n_forwards": int((R.abs() > 1e-9).any().sum()),
                     "avg_hedge_ratio_pct": 100 * (notional / E.loc[rd, currencies].sum(axis=1)).mean(),
                     "cost_pct_pa": 100 * cost.sum().sum() / yrs, "carry_pct_pa": 100 * carry.sum().sum() / yrs,
                     "spot_offset_pct_pa": 100 * (pnl.sum().sum() - carry.sum().sum()) / yrs})
    N = pd.DataFrame(nets)
    chk = pd.read_csv(ROOT / "data" / "results" / "hedge_daily.csv", index_col=0, parse_dates=True)
    chk_diff = (N["100% of all 14 currencies"] - chk["100% hedged"].reindex(N.index)).abs().max()
    print(f"check: engine 100% hedge vs hedge_basket 100% hedged, max |diff| = {chk_diff:.2e}")
    met = pd.DataFrame([metrics(N[c], rf, c) for c in N.columns]).set_index("label")
    met = met.join(pd.DataFrame(info).set_index("policy"))
    met["gain_vs_unhedged_pp_pa"] = met["cagr_pct"] - met.loc["Unhedged", "cagr_pct"]
    met["vol_cut_vs_unhedged_pp"] = met.loc["Unhedged", "ann_vol_pct"] - met["ann_vol_pct"]
    met["share_of_full_hedge_vol_cut_pct"] = 100 * met["vol_cut_vs_unhedged_pp"] / met.loc["100% of all 14 currencies", "vol_cut_vs_unhedged_pp"]
    oos_cols = ["Unhedged", "100% of all 14 currencies", "Static 50%", "Min-variance per currency, estimated 2008-2017",
                "Min-variance constrained, estimated 2008-2017", "Proxy hedge, rolling 36m: EUR + JPY + GBP", "EUR, JPY, GBP at 100% of own exposure"]
    # No position from December carries over to the first evaluation close.
    test = unh.loc[OOS_START:]
    cold = {"Unhedged": test}
    for c in oos_cols[1:]:
        cold[c] = test + rb.hedge_engine(
            pols[c].loc[OOS_START:], E.loc[test.index], s_usd.loc[test.index],
            prem.loc[test.index], spread.loc[test.index], test.index, underlying=test
        )[0]
    oos = pd.DataFrame([metrics(cold[c], rf, c) for c in oos_cols]).set_index("label")
    oos["gain_vs_unhedged_pp_pa"] = oos["cagr_pct"] - oos.loc["Unhedged", "cagr_pct"]
    oos["vol_cut_vs_unhedged_pp"] = oos.loc["Unhedged", "ann_vol_pct"] - oos["ann_vol_pct"]

    # ---- outputs
    uni.to_csv(ROOT / "data" / "results" / "opt_minvar_by_currency.csv", float_format="%.4f")
    tests.to_csv(ROOT / "data" / "results" / "opt_joint_tests.csv", float_format="%.5f", header=["value"])
    met.to_csv(ROOT / "data" / "results" / "opt_policies_metrics.csv", float_format="%.4f")
    oos.to_csv(ROOT / "data" / "results" / "opt_oos_2018_2026.csv", float_format="%.4f")
    N.to_csv(ROOT / "data" / "results" / "opt_policies_daily.csv", float_format="%.8f", date_format="%Y-%m-%d")
    nh3 = notional_hist["EUR + JPY + GBP"] * 100
    nh3.index.name = "roll_date"
    nh3.to_csv(ROOT / "data" / "results" / "opt_proxy_notionals_monthly.csv", float_format="%.3f", date_format="%Y-%m-%d")
    agg.to_csv(ROOT / "data" / "results" / "opt_aggregate_ratios.csv", float_format="%.4f", header=["exposure_weighted_ratio"])

    # ---- figures
    fig, ax = plt.subplots(figsize=(10, 4.4))
    x = np.arange(len(currencies)); order = currencies
    ax.bar(x, uni.loc[order, "h_clipped"], color="#2a78d6", width=.55, label="per-currency minimum-variance ratio, clipped to [0, 1]")
    ax.errorbar(x, uni.loc[order, "h_star"], yerr=[uni.loc[order, "h_star"] - uni.loc[order, "h_lo90"], uni.loc[order, "h_hi90"] - uni.loc[order, "h_star"]],
                fmt="o", color="#0b0b0b", ms=3, lw=1, capsize=2, label="unclipped h* with 90% interval")
    ax.scatter(x, uni.loc[order, "h_constrained_qp"], marker="s", color="#eb6834", s=28, zorder=3, label="constrained portfolio optimum")
    ax.scatter(x, uni.loc[order, "dynamic_minvar_avg_ratio_pct"] / 100, marker="_", color="#1baf7a", s=180, lw=2, zorder=3, label="dynamic minimum-variance rule, average ratio")
    ax.axhline(1, color="k", lw=.6, ls="--"); ax.axhline(0, color="k", lw=.6)
    ax.set_ylim(-1.5, 3.5); ax.set_xticks(x); ax.set_xticklabels(order); ax.set_title("Optimal static hedge ratio by currency (monthly, 2008-2026)")
    ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "BASKET_opt_ratios.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4.4))
    show = ["Unhedged", "100% of all 14 currencies", "Proxy hedge, rolling 36m: EUR + JPY + GBP", "EUR, JPY, GBP at 100% of own exposure"]
    for c in show:
        ax.plot(N.index, 100 * (1 + N[c]).cumprod(), lw=1.3, label=c)
    ax.set_yscale("log"); ax.set_yticks([60, 80, 100, 150, 200, 250]); ax.set_yticklabels([60, 80, 100, 150, 200, 250]); ax.minorticks_off(); ax.set_title("Growth of 100 USD, net of costs (log scale)"); ax.legend(frameon=False, fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "BASKET_opt_growth.png", dpi=150); plt.close(fig)

    # ---- markdown
    u = uni.copy()
    show_u = u[["avg_exposure_pct", "n_months", "beta", "hac_se", "h_star", "h_lo90", "h_hi90", "t_h1", "p_h1", "t_h0", "p_h0", "h_clipped",
                "h_unconstrained_multivariate", "h_constrained_qp", "dynamic_minvar_avg_ratio_pct"]]
    reject_h1 = [c for c in currencies if u.loc[c, "p_h1"] < 0.05 and u.loc[c, "beta"] > 0]
    below_one = [c for c in currencies if u.loc[c, "h_star"] < 1]
    m100, mqp, mp3, mo3 = (met.loc[k] for k in ("100% of all 14 currencies", "Min-variance constrained, all currencies (in sample)",
                                                  "Proxy hedge, rolling 36m: EUR + JPY + GBP", "EUR, JPY, GBP at 100% of own exposure"))
    md = ["", "## Optimal static hedge ratio and factor hedge (B.4)", "",
          f"Monthly returns, 2008-2026 (Newey-West, {LAGS} lags). For each currency the local return of the holdings in that currency is regressed on the "
          "USD return of the currency; the variance-minimising ratio is h* = 1 + beta. beta > 0 means the local market falls when its currency falls, so "
          "the optimum exceeds a full hedge; beta < 0 means the currency already offsets part of the local risk. Tests: h* = 1 (beta = 0, full hedge "
          "optimal) and h* = 0 (beta = -1, no hedge optimal). The multivariate column uses the regression of the whole portfolio's local return on all "
          "fourteen currencies and divides by the average weight; the constrained column is the portfolio optimum with every ratio held in [0, 1].", "",
          "### Minimum-variance ratio by currency", "", show_u.round(3).to_markdown(), "",
          f"**Reading.** h* is above one for {len(currencies) - len(below_one)} of {len(currencies)} currencies and significantly so for {len(reject_h1)} "
          f"({', '.join(reject_h1)}); it is below one for {', '.join(below_one) if below_one else 'none'}. "
          f"h* = 0 is not rejected for {', '.join(c for c in currencies if u.loc[c, 'p_h0'] > 0.05) or 'any currency'}. "
          + (f"The yen is the exception: h* = {u.loc['JPY', 'h_star']:.2f} ({u.loc['JPY', 'h_lo90']:.2f} to {u.loc['JPY', 'h_hi90']:.2f}); it rose when Japanese "
             f"and global markets fell, so a partial hedge keeps part of a haven, and the constrained optimum estimated on 2008-2017 left the yen "
             f"unhedged altogether (ratio {u.loc['JPY', 'h_constrained_qp_est_2008_2017']:.2f}). " if "JPY" in below_one else "")
          + "The unconstrained portfolio optimum is not a hedge policy: it goes short the risk currencies several times their weight and long the funding "
          f"currencies, an active factor bet. Constrained to [0, 1], the optimum hedges {100 * agg['qp']:.0f}% of the non-USD exposure on average (per-currency rule: "
          f"{100 * agg['uni_clipped']:.0f}%), against the dynamic rule's realised {uni['dynamic_minvar_avg_ratio_pct'].mul(wbar[currencies]).sum() / wbar.sum():.0f}%: "
          "with every ratio capped at one, the optimal static policy is the full hedge.", "",
          "### Joint test and variance accounting (monthly)", "", tests.round(4).to_frame("value").to_markdown(), "",
          "F tests that the whole portfolio's local return is unrelated to the fourteen currency returns (all betas zero); its rejection is the statistical "
          "statement behind 'the currencies amplify local risk'. The variance rows compare the unhedged portfolio, the full hedge, the constrained and the "
          "unconstrained optimum in sample.", "",
          "### Policies priced with the forward engine (net of costs, same mechanics as Parts B.1 and C)", "",
          met[["cagr_pct", "ann_vol_pct", "monthly_vol_ann_pct", "sharpe_vs_tbill", "max_drawdown_pct", "worst_month_pct", "n_forwards", "avg_hedge_ratio_pct",
               "cost_pct_pa", "carry_pct_pa", "spot_offset_pct_pa", "gain_vs_unhedged_pp_pa", "vol_cut_vs_unhedged_pp", "share_of_full_hedge_vol_cut_pct"]].round(2).to_markdown(), "",
          f"**Reading.** The full 14-currency hedge cuts volatility by {m100['vol_cut_vs_unhedged_pp']:.2f} points at {m100['cost_pct_pa']:.2f}% a year and earned "
          f"{m100['carry_pct_pa']:.2f}% a year of carry. Three forwards in EUR, JPY and GBP with rolling regression notionals keep "
          f"{mp3['share_of_full_hedge_vol_cut_pct']:.0f}% of that cut ({mp3['vol_cut_vs_unhedged_pp']:.2f} points) for {mp3['cost_pct_pa']:.2f}% a year; the same "
          f"three currencies hedged at their own exposure keep {mo3['share_of_full_hedge_vol_cut_pct']:.0f}%. The proxy hedge also returned more "
          f"({mp3['gain_vs_unhedged_pp_pa']:+.2f} against {m100['gain_vs_unhedged_pp_pa']:+.2f} points a year); "
          f"{100 * (mp3['carry_pct_pa'] - m100['carry_pct_pa']) / (mp3['gain_vs_unhedged_pp_pa'] - m100['gain_vs_unhedged_pp_pa']):.0f}% of the difference is carry "
          f"({mp3['carry_pct_pa']:.2f}% against {m100['carry_pct_pa']:.2f}% a year): the dollar hedger is paid to sell the euro, yen and franc forward and pays to sell "
          "the rupee, real and peso, so a G3-only hedge collects carry that the full hedge gives back on its emerging-market legs. The rest is spot: the notionals "
          "exceed the own exposure in the euro, a short-euro position that paid as the euro fell over the sample. The risk-reduction comparison is the fair one. "
          f"The constrained optimum reaches {mqp['vol_cut_vs_unhedged_pp']:.2f} points in sample, {mqp['vol_cut_vs_unhedged_pp'] - m100['vol_cut_vs_unhedged_pp']:+.2f} "
          "against the full hedge, and the monthly volatilities of the full hedge, the per-currency rule and the constrained optimum are identical to two decimals.", "",
          f"### Out of sample, {OOS_START[:4]}-2026: ratios and notionals estimated on 2008-2017 (or rolling)", "",
          oos[["cagr_pct", "ann_vol_pct", "monthly_vol_ann_pct", "sharpe_vs_tbill", "max_drawdown_pct", "gain_vs_unhedged_pp_pa", "vol_cut_vs_unhedged_pp"]].round(2).to_markdown(), "",
          "### Rolling proxy-hedge notionals, EUR + JPY + GBP (% of portfolio, at each roll)", "",
          nh3.describe().loc[["mean", "min", "max"]].round(1).to_markdown(), "",
          "Full series: data/results/opt_proxy_notionals_monthly.csv. The regression over-hedges the euro to cover the franc, krona and other correlated "
          "currencies; the notionals move with the 36-month window, which is turnover the own-exposure hedge does not have. Figures: "
          "data/figures/BASKET_opt_ratios.png, BASKET_opt_growth.png.", ""]
    p = ROOT / "docs" / "full_results.md"
    txt = p.read_text(encoding="utf-8")
    cut = txt.find("\n## Optimal static hedge ratio")
    if cut > 0:
        nxt = txt.find("\n## ", cut + 5)
        txt = txt[:cut] + (txt[nxt:] if nxt > 0 else "")
    anchor = txt.find("\n## Dynamic hedging horse race")
    block = "\n".join(md)
    txt = (txt[:anchor] + block + txt[anchor:]) if anchor > 0 else txt + block
    p.write_text(txt, encoding="utf-8")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(show_u.round(3).to_string()); print(); print(tests.round(4).to_string()); print()
    print(met[["cagr_pct", "ann_vol_pct", "sharpe_vs_tbill", "max_drawdown_pct", "n_forwards", "avg_hedge_ratio_pct", "cost_pct_pa", "gain_vs_unhedged_pp_pa", "vol_cut_vs_unhedged_pp", "share_of_full_hedge_vol_cut_pct"]].round(2).to_string())
    print(); print(oos[["cagr_pct", "ann_vol_pct", "sharpe_vs_tbill", "max_drawdown_pct", "gain_vs_unhedged_pp_pa", "vol_cut_vs_unhedged_pp"]].round(2).to_string())
    print(); print(nh3.describe().loc[["mean", "min", "max"]].round(1).to_string()); print(agg.round(3).to_string())


if __name__ == "__main__":
    sys.exit(main())
