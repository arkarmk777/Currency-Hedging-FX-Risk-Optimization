"""
information_tests.py -- Part C.2: what do the hedging signals know?

    python pipeline/information_tests.py      (after dynamic_hedge.py)

Monthly, at the roll days of the hedge engine, for every currency: the appreciation of the currency over the contract month
ds, the forward premium p the hedger is paid, the trend distance (spot over its 12-month average, minus one), the rolling
36-month beta the minimum-variance rule uses, and the hedge return per unit of exposure hr = p - ds.
(a) Predictive regressions: hr(t+1) on the carry signal p(t) and on the trend distance (per currency, Newey-West; pooled with
    currency fixed effects and month-clustered errors), plus the hedge return conditional on what each rule said; for the
    minimum-variance signal, whether the trailing beta predicts the realised beta of the next twelve months.
(b) Granger causality in a VAR of the dollar factor (the replica's exposure-weighted currency return) with the aggregate carry
    and trend signals, lag order by AIC, both directions; the same per currency for EUR, JPY and GBP.
(c) Persistence: ACF and PACF, AR(1) half-life, ARMA order by AICc and Ljung-Box on the residuals for each aggregate signal,
    set against the turnover each rule produced.
(d) Out-of-sample forecasts of ds from expanding-window regressions on the signals against the random walk (no change) and
    the historical mean: RMSE, MAE, MASE, Diebold-Mariano t.
Outputs: data/results/it_*.csv, data/figures/BASKET_it_*.png, a section inserted into docs/full_results.md
before the robustness section.
"""
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.api import VAR
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_basket as bb                                        # noqa: E402
import dynamic_hedge as dh                                       # noqa: E402
import robustness as rb                                          # noqa: E402

ROOT, FIG = bb.ROOT, bb.FIG
LAGS = 6
TRAIN0 = 60                                                      # months before the first out-of-sample forecast
G3 = ["EUR", "JPY", "GBP"]
warnings.filterwarnings("ignore")


def hac(y, X):
    return sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": LAGS})


def pooled(df, ycol, xcols):
    dums = pd.get_dummies(df["currency"]).astype(float)
    X = pd.concat([df[xcols], dums], axis=1)
    groups = pd.factorize(df["month"])[0]
    return sm.OLS(df[ycol].values, X.values).fit(cov_type="cluster", cov_kwds={"groups": groups})


def build_panel():
    E_all, daily, attr, cal, spot, prem, spread, currencies = dh.build_inputs()
    E = E_all[currencies]
    s_usd = 1 / spot[currencies]
    is_roll, per = rb.roll_days(cal, "M")
    rd = cal[is_roll]
    ma = s_usd.rolling(252, min_periods=126).mean()
    m_loc = (1 + attr["local"]).resample("ME").prod() - 1
    m_fx = (1 + s_usd.pct_change().fillna(0)).resample("ME").prod() - 1
    rows = []
    for c in currencies:
        s0 = s_usd[c].reindex(rd[:-1]).values; s1 = s_usd[c].reindex(rd[1:]).values
        for i, d in enumerate(rd[:-1]):
            prev_m = dh.prev_month_end(d)
            hl = m_loc.loc[:prev_m].iloc[-36:]; hf = m_fx[c].loc[:prev_m].iloc[-36:]
            mv = hl.cov(hf) / hf.var() if (len(hl) >= 24 and hf.var() > 0) else np.nan
            fl = m_loc.loc[m_loc.index > prev_m].iloc[:12]; ff = m_fx[c].loc[m_fx.index > prev_m].iloc[:12]
            fwd = fl.cov(ff) / ff.var() if (len(fl) == 12 and ff.var() > 0) else np.nan
            rows.append({"currency": c, "month": d, "ds": s1[i] / s0[i] - 1, "p": prem.loc[d, c], "p_ann": 12 * prem.loc[d, c],
                         "tdist": s_usd.loc[d, c] / ma.loc[d, c] - 1 if not np.isnan(ma.loc[d, c]) else np.nan,
                         "w": E.loc[d, c], "mv_beta": mv, "fwd_beta12": fwd})
    P = pd.DataFrame(rows)
    P["hr"] = P["p"] - P["ds"]
    P["carry_says_hedge"] = np.where(P["p_ann"] > 0.005, 1.0, np.where(P["p_ann"] < -0.005, 0.0, np.nan))
    P["trend_says_hedge"] = np.where(P["tdist"] < 0, 1.0, 0.0)
    P.loc[P["tdist"].isna(), "trend_says_hedge"] = np.nan
    P = P[P["w"] > 1e-6].reset_index(drop=True)                 # only months in which the currency was held
    return P, currencies, daily


def predictive(P, currencies):
    rows = []
    for c in currencies:
        d = P[P["currency"] == c]
        for sig, lab in (("p", "carry: hedge return on the premium"), ("tdist", "trend: hedge return on the trend distance")):
            dd = d[["hr", sig]].dropna()
            res = hac(dd["hr"], dd[sig].to_frame(sig))
            rows.append({"currency": c, "signal": lab, "n": int(res.nobs), "slope": res.params[sig], "nw_se": res.bse[sig], "t": res.tvalues[sig],
                         "p": res.pvalues[sig], "r2": res.rsquared})
    per = pd.DataFrame(rows)
    pool_rows = []
    for sig, lab in (("p", "carry: hedge return on the premium"), ("tdist", "trend: hedge return on the trend distance")):
        dd = P.dropna(subset=["hr", sig])
        res = pooled(dd, "hr", [sig])
        pool_rows.append({"signal": lab, "n": int(res.nobs), "slope": res.params[0], "se_cluster": res.bse[0], "t": res.params[0] / res.bse[0],
                          "p": 2 * (1 - stats.norm.cdf(abs(res.params[0] / res.bse[0])))})
    pool = pd.DataFrame(pool_rows).set_index("signal")
    # conditional means: hedge return when the rule said hedge vs not
    cond_rows = []
    for ind, lab in (("carry_says_hedge", "carry rule"), ("trend_says_hedge", "trend rule")):
        dd = P.dropna(subset=["hr", ind])
        m1 = 12 * 100 * dd.loc[dd[ind] == 1, "hr"].mean(); m0 = 12 * 100 * dd.loc[dd[ind] == 0, "hr"].mean()
        res = pooled(dd, "hr", [ind])
        cond_rows.append({"rule": lab, "months_hedge": int((dd[ind] == 1).sum()), "months_no_hedge": int((dd[ind] == 0).sum()),
                          "hedge_return_when_hedging_pct_pa": m1, "hedge_return_when_not_pct_pa": m0, "difference_pct_pa": m1 - m0,
                          "t_cluster_month": res.params[0] / res.bse[0], "p": 2 * (1 - stats.norm.cdf(abs(res.params[0] / res.bse[0])))})
    cond = pd.DataFrame(cond_rows).set_index("rule")
    # minimum-variance signal: trailing 36m beta vs the realised beta of the next 12 months. The forward windows of consecutive
    # months share eleven months, so the full panel overstates precision; the second row keeps one observation per currency per year.
    dd = P.dropna(subset=["mv_beta", "fwd_beta12"]).copy()
    dd["k"] = dd.groupby("currency").cumcount()
    rows = []
    for label, sub in (("all monthly observations (overlapping windows)", dd), ("non-overlapping: one observation per currency per year", dd[dd["k"] % 12 == 0])):
        res = pooled(sub, "fwd_beta12", ["mv_beta"])
        rows.append({"sample": label, "n": int(res.nobs), "slope": res.params[0], "se_cluster": res.bse[0], "t_slope_0": res.params[0] / res.bse[0],
                     "t_slope_1": (res.params[0] - 1) / res.bse[0], "corr": sub["mv_beta"].corr(sub["fwd_beta12"]),
                     "share_trailing_beta_above_0": (sub["mv_beta"] > 0).mean(), "share_forward_beta_above_0": (sub["fwd_beta12"] > 0).mean(),
                     "share_same_sign": ((sub["mv_beta"] > 0) == (sub["fwd_beta12"] > 0)).mean(),
                     "mean_trailing_beta": sub["mv_beta"].mean(), "mean_forward_beta": sub["fwd_beta12"].mean()})
    mvp = pd.DataFrame(rows).set_index("sample")
    return per, pool, cond, mvp


def aggregates(P):
    def wavg(col):
        g = P.dropna(subset=[col]).groupby("month")
        return g.apply(lambda x: np.average(x[col], weights=x["w"]))
    A = pd.DataFrame({"dollar": wavg("ds"), "carry_agg": wavg("p_ann"), "trend_agg": wavg("tdist"), "mv_agg": wavg("mv_beta")})
    return A


def granger(A, P):
    rows = []
    def run(df, label, caused, causing_list):
        df = df.dropna()
        model = VAR(df)
        try:
            lag = int(model.select_order(6).aic)
        except Exception:
            lag = 1
        lag = max(1, lag)
        res = model.fit(lag)
        for causing in causing_list:
            t = res.test_causality(caused, [causing], kind="f")
            rows.append({"system": label, "direction": f"{causing} -> {caused}", "lags_aic": lag, "n": int(res.nobs), "F": float(t.test_statistic), "p": float(t.pvalue)})
    run(A[["dollar", "carry_agg", "trend_agg"]], "aggregate: dollar factor, carry, trend", "dollar", ["carry_agg", "trend_agg"])
    run(A[["dollar", "carry_agg", "trend_agg"]], "aggregate: dollar factor, carry, trend", "carry_agg", ["dollar"])
    run(A[["dollar", "carry_agg", "trend_agg"]], "aggregate: dollar factor, carry, trend", "trend_agg", ["dollar"])
    for c in G3:
        d = P[P["currency"] == c].set_index("month")[["ds", "p_ann", "tdist"]].rename(columns={"ds": f"ds_{c}", "p_ann": f"carry_{c}", "tdist": f"trend_{c}"})
        run(d, f"{c}: appreciation, carry, trend", f"ds_{c}", [f"carry_{c}", f"trend_{c}"])
    return pd.DataFrame(rows)


def aicc(res, n):
    k = len(res.params)
    return res.aic + 2 * k * (k + 1) / max(n - k - 1, 1)


def persistence(A, P, dyn_met):
    rows, acfs = [], {}
    turnover = {"carry_agg": dyn_met.loc["carry", "turnover_ratio_change_pp_pm"] if "carry" in dyn_met.index else np.nan,
                "trend_agg": dyn_met.loc["trend", "turnover_ratio_change_pp_pm"] if "trend" in dyn_met.index else np.nan,
                "mv_agg": dyn_met.loc["minvar", "turnover_ratio_change_pp_pm"] if "minvar" in dyn_met.index else np.nan}
    names = {"carry_agg": "carry signal (exposure-weighted premium, % pa)", "trend_agg": "trend signal (spot over 12m average, minus 1)", "mv_agg": "minimum-variance signal (36m beta)"}
    for col in ("carry_agg", "trend_agg", "mv_agg"):
        x = A[col].dropna()
        a = acf(x, nlags=12, fft=False); pa = pacf(x, nlags=12)
        acfs[col] = (a, pa)
        ar = hac(x.iloc[1:].values, x.shift(1).dropna().to_frame("lag"))
        phi = ar.params["lag"]
        hl = np.log(0.5) / np.log(phi) if 0 < phi < 1 else np.inf
        best = None
        for p_ in range(0, 4):
            for q_ in range(0, 4):
                try:
                    r = ARIMA(x.values, order=(p_, 0, q_), trend="c").fit()
                    crit = aicc(r, len(x))
                    if best is None or crit < best[0]:
                        best = (crit, p_, q_, r)
                except Exception:
                    continue
        lb = acorr_ljungbox(best[3].resid, lags=[12])["lb_pvalue"].iloc[0]
        rows.append({"signal": names[col], "n_months": len(x), "acf_1": a[1], "acf_6": a[6], "acf_12": a[12], "ar1_phi": phi,
                     "half_life_months": hl, "arma_order_aicc": f"ARMA({best[1]},{best[2]})", "ljung_box_12_p": lb,
                     "rule_turnover_pp_per_month": turnover[col]})
    pers = pd.DataFrame(rows).set_index("signal")
    cur_rows = []
    for c, d in P.groupby("currency"):
        d = d.set_index("month")
        r = {"currency": c}
        for col, lab in (("p_ann", "carry"), ("tdist", "trend"), ("mv_beta", "minvar")):
            x = d[col].dropna()
            if len(x) > 30:
                a1 = acf(x, nlags=1, fft=False)[1]
                r[f"acf1_{lab}"] = a1
                r[f"half_life_{lab}"] = np.log(0.5) / np.log(a1) if 0 < a1 < 1 else np.inf
        cur_rows.append(r)
    per_cur = pd.DataFrame(cur_rows).set_index("currency")
    return pers, per_cur, acfs


def oos_forecasts(P, currencies):
    rows = []
    for c in currencies:
        d = P[P["currency"] == c].dropna(subset=["ds", "p", "tdist"]).reset_index(drop=True)
        n = len(d)
        if n < TRAIN0 + 24:
            continue
        y = d["ds"].values
        preds = {"random walk (no change)": [], "historical mean": [], "carry (premium)": [], "trend distance": [], "carry + trend": []}
        for t in range(TRAIN0, n):
            preds["random walk (no change)"].append(0.0)
            preds["historical mean"].append(y[:t].mean())
            for key, cols in (("carry (premium)", ["p"]), ("trend distance", ["tdist"]), ("carry + trend", ["p", "tdist"])):
                Xtr = sm.add_constant(d[cols].iloc[:t].values); b = np.linalg.lstsq(Xtr, y[:t], rcond=None)[0]
                preds[key].append(float(np.r_[1.0, d[cols].iloc[t].values] @ b))
        actual = y[TRAIN0:]
        scale = np.mean(np.abs(y[:TRAIN0]))                                # in-sample MAE of the no-change forecast
        e_rw = actual - 0.0
        for key, pr in preds.items():
            e = actual - np.array(pr)
            dloss = e_rw ** 2 - e ** 2
            dm = hac(dloss, pd.DataFrame(index=range(len(dloss)))).tvalues["const"] if key != "random walk (no change)" else np.nan
            rows.append({"currency": c, "model": key, "n_forecasts": len(e), "rmse_pct": 100 * np.sqrt(np.mean(e ** 2)), "mae_pct": 100 * np.mean(np.abs(e)),
                         "mase": np.mean(np.abs(e)) / scale, "rmse_ratio_to_rw": np.sqrt(np.mean(e ** 2)) / np.sqrt(np.mean(e_rw ** 2)), "dm_t_vs_rw": dm})
    O = pd.DataFrame(rows)
    summ = O[O["model"] != "random walk (no change)"].groupby("model").agg(currencies=("currency", "count"), mean_rmse_ratio=("rmse_ratio_to_rw", "mean"),
                                                                            beats_rw=("rmse_ratio_to_rw", lambda s: int((s < 1).sum())),
                                                                            dm_t_above_2=("dm_t_vs_rw", lambda s: int((s > 2).sum())),
                                                                            dm_t_below_minus2=("dm_t_vs_rw", lambda s: int((s < -2).sum())),
                                                                            mean_mase=("mase", "mean"))
    return O, summ


def figures(acfs, O):
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.2), sharey="row")
    labels = {"carry_agg": "carry signal", "trend_agg": "trend signal", "mv_agg": "minimum-variance signal"}
    for j, col in enumerate(("carry_agg", "trend_agg", "mv_agg")):
        a, pa = acfs[col]
        axes[0, j].bar(range(1, 13), a[1:13], color="#2a78d6"); axes[0, j].set_title(f"ACF, {labels[col]}", fontsize=9)
        axes[1, j].bar(range(1, 13), pa[1:13], color="#eb6834"); axes[1, j].set_title(f"PACF, {labels[col]}", fontsize=9)
        for ax in axes[:, j]:
            ax.axhline(0, color="k", lw=.6); ax.axhline(1.96 / np.sqrt(220), color="grey", lw=.6, ls="--"); ax.axhline(-1.96 / np.sqrt(220), color="grey", lw=.6, ls="--"); ax.grid(axis="y", alpha=.3)
    fig.suptitle("Autocorrelation of the aggregate hedging signals, monthly, 12 lags", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "BASKET_it_acf.png", dpi=150); plt.close(fig)
    piv = O.pivot(index="currency", columns="model", values="rmse_ratio_to_rw")[["historical mean", "carry (premium)", "trend distance", "carry + trend"]]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    piv.plot.bar(ax=ax, width=.8, color=["#898781", "#2a78d6", "#eb6834", "#1baf7a"])
    ax.axhline(1, color="k", lw=.8); ax.set_ylim(0.9, 1.15); ax.set_title("Out-of-sample RMSE relative to the random walk (no change), expanding window, monthly appreciation")
    ax.legend(frameon=False, fontsize=8, ncol=4); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "BASKET_it_oos.png", dpi=150); plt.close(fig)


def main():
    P, currencies, daily = build_panel()
    dyn_met = pd.read_csv(ROOT / "data" / "results" / "dynamic_metrics.csv", index_col=0)
    per, pool, cond, mvp = predictive(P, currencies)
    A = aggregates(P)
    gr = granger(A, P)
    pers, per_cur, acfs = persistence(A, P, dyn_met)
    O, summ = oos_forecasts(P, currencies)
    figures(acfs, O)
    P.to_csv(ROOT / "data" / "results" / "it_panel_monthly.csv", index=False, float_format="%.6f")
    A.to_csv(ROOT / "data" / "results" / "it_aggregate_signals.csv", float_format="%.6f", date_format="%Y-%m-%d")
    per.to_csv(ROOT / "data" / "results" / "it_predictive_by_currency.csv", index=False, float_format="%.5f")
    pool.to_csv(ROOT / "data" / "results" / "it_predictive_pooled.csv", float_format="%.5f")
    cond.to_csv(ROOT / "data" / "results" / "it_conditional_means.csv", float_format="%.4f")
    mvp.to_csv(ROOT / "data" / "results" / "it_minvar_persistence.csv", float_format="%.4f")
    gr.to_csv(ROOT / "data" / "results" / "it_granger.csv", index=False, float_format="%.4f")
    pers.to_csv(ROOT / "data" / "results" / "it_persistence.csv", float_format="%.4f")
    pd.DataFrame({f"{k}_{col}": v[j][1:13] for col, v in acfs.items() for j, k in enumerate(("acf", "pacf"))}, index=pd.Index(range(1, 13), name="lag")).to_csv(ROOT / "data" / "results" / "it_acf.csv", float_format="%.4f")
    per_cur.to_csv(ROOT / "data" / "results" / "it_persistence_by_currency.csv", float_format="%.3f")
    O.to_csv(ROOT / "data" / "results" / "it_oos_by_currency.csv", index=False, float_format="%.5f")
    summ.to_csv(ROOT / "data" / "results" / "it_oos_summary.csv", float_format="%.4f")

    # readings
    pc, pt = pool.iloc[0], pool.iloc[1]
    cc, ct = cond.loc["carry rule"], cond.loc["trend rule"]
    sig_c = per[(per["signal"].str.startswith("carry")) & (per["p"] < 0.05)]["currency"].tolist()
    sig_t = per[(per["signal"].str.startswith("trend")) & (per["p"] < 0.05)]["currency"].tolist()
    g_c = gr[gr["direction"] == "carry_agg -> dollar"].iloc[0]; g_t = gr[gr["direction"] == "trend_agg -> dollar"].iloc[0]
    g_rev = gr[gr["direction"].isin(["dollar -> carry_agg", "dollar -> trend_agg"])]
    g3 = gr[gr["system"].str.match(r"^(EUR|JPY|GBP):")]
    oc, ot, ob, om = (summ.loc[k] for k in ("carry (premium)", "trend distance", "carry + trend", "historical mean"))
    mv_all, mv_no = mvp.iloc[0], mvp.iloc[1]
    read_a = (f"**Reading.** Pooled across currencies, the hedge return rises {pc['slope']:.2f} points for each point of forward premium (t = {pc['t']:.2f}); "
              "this slope equals one minus the Fama beta of B.5, so a slope near one says the hedger keeps the premium and a slope near zero says the forward is "
              f"unbiased. When the carry rule said hedge, the hedge return averaged {cc['hedge_return_when_hedging_pct_pa']:.2f}% a year; when it said do not, "
              f"{cc['hedge_return_when_not_pct_pa']:.2f}% (difference t = {cc['t_cluster_month']:.2f}): the right sign, far from significant. The trend distance has a "
              f"pooled slope of {pt['slope']:.2f} (t = {pt['t']:.2f}), and the trend rule's conditional means are {ct['hedge_return_when_hedging_pct_pa']:.2f}% against "
              f"{ct['hedge_return_when_not_pct_pa']:.2f}% a year (t = {ct['t_cluster_month']:.2f}){': the wrong sign' if ct['difference_pct_pa'] < 0 else ''}. "
              f"Currency by currency the carry slope is significant for {', '.join(sig_c) if sig_c else 'no currency'} and the trend slope for "
              f"{', '.join(sig_t) if sig_t else 'no currency'}. The minimum-variance signal is about risk, not return. Its sign is persistent: the trailing beta and the "
              f"realised beta of the following year are both positive in {100 * mv_all['share_trailing_beta_above_0']:.0f}% and {100 * mv_all['share_forward_beta_above_0']:.0f}% "
              f"of currency-months and agree in sign in {100 * mv_all['share_same_sign']:.0f}%. Its size is not: the slope of the forward beta on the trailing beta is "
              f"{mv_all['slope']:.2f} on the full panel and {mv_no['slope']:.2f} on non-overlapping annual observations (t = {mv_no['t_slope_0']:.1f} against zero, "
              f"{mv_no['t_slope_1']:.1f} against one), so a high trailing beta is followed by a lower one. The rule's value is therefore the structural near-full hedge "
              "that a positive beta implies, not its month-to-month variation.")
    one_lag_sig = pc["p"] < 0.05
    read_b = (f"**Reading.** In the aggregate VAR (lag order {int(g_c['lags_aic'])} by AIC) the carry signal "
              f"{'Granger-causes' if g_c['p'] < 0.05 else 'does not Granger-cause'} the dollar factor (F = {g_c['F']:.2f}, p = {g_c['p']:.3f}) and the trend signal "
              f"{'does' if g_t['p'] < 0.05 else 'does not'} (F = {g_t['F']:.2f}, p = {g_t['p']:.3f}); the reverse direction, dollar moves feeding the signals, has "
              f"p = {g_rev['p'].min():.3f} at best, which is mechanical for the trend distance. For the euro, yen and sterling individually, "
              f"{int((g3['p'] < 0.05).sum())} of {len(g3)} signal-to-return tests reject at 5%. "
              + ("The aggregate carry test rejects with six lags while the one-lag predictive regression above does not; the premium is a near-nonstationary regressor "
                 "(B.5), so a six-lag F-test on it is approximate, and the one-step regression is the one that maps to a monthly rule. "
                 if (g_c["p"] < 0.05 and not one_lag_sig) else "The premium is a near-nonstationary regressor (B.5), so these F-tests are approximate; they agree with the predictive regressions. ")
              + "The rejection is not stable across lag lengths or without 2008-2009 (data/results/xc_toda_yamamoto.csv). "
              + "Nothing here would let the rule anticipate the dollar; what the carry signal knows is the premium it will collect.")
    least = pers["acf_1"].idxmin()
    read_c = (f"**Reading.** The carry signal has a first-order autocorrelation of {pers.iloc[0]['acf_1']:.2f} and a half-life of {pers.iloc[0]['half_life_months']:.1f} months, "
              f"the trend distance {pers.iloc[1]['acf_1']:.2f} and {pers.iloc[1]['half_life_months']:.1f} months, the minimum-variance beta {pers.iloc[2]['acf_1']:.2f} and "
              f"{pers.iloc[2]['half_life_months']:.0f} months. Turnover follows persistence and the mapping together: the three rules changed their ratios by "
              f"{pers.iloc[0]['rule_turnover_pp_per_month']:.1f}, {pers.iloc[1]['rule_turnover_pp_per_month']:.1f} and {pers.iloc[2]['rule_turnover_pp_per_month']:.1f} points a month. "
              "The carry rule's dead band of half a point a year absorbs most of its signal's movement, while the trend rule is a 0/1 switch at the moving average and "
              "trades every crossing; its edge, if any, has to pay for that. Orders by AICc: "
              f"{', '.join(pers['arma_order_aicc'])}; Ljung-Box on the residuals p = {', '.join(f'{v:.2f}' for v in pers['ljung_box_12_p'])}.")
    read_d = (f"**Reading.** Out of sample (expanding window from {TRAIN0} months, {int(O['n_forecasts'].max())} forecasts per currency), the carry regression beats the "
              f"random walk in {int(oc['beats_rw'])} of {int(oc['currencies'])} currencies with a mean RMSE ratio of {oc['mean_rmse_ratio']:.3f}, the trend distance in "
              f"{int(ot['beats_rw'])} ({ot['mean_rmse_ratio']:.3f}), both together in {int(ob['beats_rw'])} ({ob['mean_rmse_ratio']:.3f}), and the historical mean in "
              f"{int(om['beats_rw'])} ({om['mean_rmse_ratio']:.3f}). Diebold-Mariano t-statistics above 2 in favour of a signal: {int(oc['dm_t_above_2'])} (carry), "
              f"{int(ot['dm_t_above_2'])} (trend), {int(ob['dm_t_above_2'])} (both); below -2, in favour of the random walk: {int(oc['dm_t_below_minus2'])}, "
              f"{int(ot['dm_t_below_minus2'])}, {int(ob['dm_t_below_minus2'])}. MASE scales the forecast MAE by the in-sample MAE of the no-change forecast "
              "over the first training window. The random walk is the benchmark to beat for a currency, and here it is not beaten: the signals time the hedge "
              "return through the premium they collect, not by forecasting the spot.")
    md = ["", "## Information tests on the hedging signals (C.2)", "",
          "Monthly observations at the hedge roll days, one per currency and month in which the currency was held: ds is the appreciation of the currency "
          "against the dollar over the contract month, p the forward premium the hedger is paid (annualised as p_ann), the trend distance is spot over its "
          "12-month average minus one (negative means the currency is below trend and the trend rule hedges), and hr = p - ds is the hedge return per unit "
          f"of exposure before costs. Newey-West standard errors ({LAGS} lags) per currency; pooled regressions carry currency fixed effects and cluster errors by month.", "",
          "### (a) Do the signals predict the hedge return?", "", "Pooled:", "", pool.round(3).to_markdown(), "",
          "Hedge return conditional on what the rule said:", "", cond.round(2).to_markdown(), "",
          "Minimum-variance signal: trailing 36-month beta against the realised beta of the following twelve months (pooled, clustered by month):", "",
          mvp.round(3).to_markdown(), "", read_a, "",
          "Per currency (slope, Newey-West t, p, R-squared):", "",
          per.pivot(index="currency", columns="signal", values=["slope", "t", "p", "r2"]).round(3).to_markdown(), "",
          "### (b) Granger causality (VAR, lag order by AIC)", "", gr.round(3).to_markdown(index=False), "", read_b, "",
          "### (c) Persistence of the signals", "", pers.round(3).to_markdown(), "", read_c, "",
          "Per currency, first-order autocorrelation and half-life in months:", "", per_cur.round(2).to_markdown(), "",
          "### (d) Out-of-sample forecasts of the monthly appreciation against the random walk", "", summ.round(3).to_markdown(), "", read_d, "",
          "Per currency: data/results/it_oos_by_currency.csv. Figures: data/figures/BASKET_it_acf.png, BASKET_it_oos.png.", ""]
    p = ROOT / "docs" / "full_results.md"
    txt = p.read_text(encoding="utf-8")
    cut = txt.find("\n## Information tests on the hedging signals")
    if cut > 0:
        nxt = txt.find("\n## ", cut + 5)
        txt = txt[:cut] + (txt[nxt:] if nxt > 0 else "")
    anchor = txt.find("\n## Robustness")
    block = "\n".join(md)
    txt = (txt[:anchor] + block + txt[anchor:]) if anchor > 0 else txt + block
    p.write_text(txt, encoding="utf-8")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(pool.round(3).to_string()); print(); print(cond.round(2).to_string()); print(); print(mvp.round(3).to_string()); print()
    print(gr.round(3).to_string(index=False)); print(); print(pers.round(3).to_string()); print(); print(summ.round(3).to_string())


if __name__ == "__main__":
    sys.exit(main())
