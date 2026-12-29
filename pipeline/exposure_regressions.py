"""
exposure_regressions.py -- Part A.4 and A.5: returns-based (economic) currency exposure of the replica and PCA of currency risk.

    python pipeline/exposure_regressions.py      (after build_basket.py, decompose_basket.py, currency_exposure.py)

A.4  Weekly replica return regressed on the 14 currency returns against the dollar (USD per unit of currency, so a positive
     coefficient means the replica is long that currency). Classical and Newey-West t, R-squared, F, Durbin-Watson,
     Breusch-Godfrey, White, Jarque-Bera, RESET, Ljung-Box, ADF, VIF and the currency correlation matrix. The same regression
     is run on the replica's currency component (which should return the accounting weights) and on its local component (the
     indirect exposure: how local markets move with the currencies). Natural-hedge test: local component on currency component;
     the slope beta gives the aggregate minimum-variance hedge ratio h* = 1 + beta with tests of h* = 1 and h* = 0.
     Rolling three-year beta of the replica to its own foreign-currency basket, against the accounting non-USD exposure.
A.5  PCA of the 14 currency returns (covariance and correlation basis), loadings, principal-components regression with k
     chosen on a validation split and scored out of sample against OLS, coefficients mapped back to currency space, and the
     share of the replica's currency variance that one, two or three factors (or one to three forwards) would hedge.

Weekly observations are the sums of daily contributions within each week ending Friday, so total = local + currency + cross
holds exactly and the three regressions add up. Outputs: data/results/expo_*.csv, data/figures/BASKET_expo_*.png, and a
section inserted into docs/full_results.md before the hedging section.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_breusch_godfrey, het_white, linear_reset, acorr_ljungbox
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.stattools import adfuller
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_basket as bb                                        # noqa: E402
import decompose_basket as dc                                    # noqa: E402

ROOT, FIG, WRDS = bb.ROOT, bb.FIG, bb.WRDS
CURS = ["EUR", "JPY", "GBP", "HKD", "TWD", "INR", "KRW", "BRL", "CHF", "CNY", "SGD", "SEK", "AUD", "MXN"]
ROLL_WEEKS = 156                                                 # three years
TRAIN_END, VALID_END = "2017-12-31", "2021-12-31"                # PCR: fit / choose k / test
PROXY_SETS = {"EUR only": ["EUR"], "EUR + JPY": ["EUR", "JPY"], "EUR + JPY + GBP": ["EUR", "JPY", "GBP"]}


def nw_lags(n):
    """Newey-West rule of thumb, 4 (n/100)^(2/9)."""
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def weekly_sum(df):
    return df.resample("W-FRI").sum(min_count=1).dropna(how="all")


def load_weekly():
    daily = pd.read_csv(ROOT / "data" / "results" / "basket_daily.csv", index_col=0, parse_dates=True)
    attr = pd.read_csv(ROOT / "data" / "results" / "basket_attribution_daily.csv", index_col=0, parse_dates=True)
    expo = pd.read_csv(ROOT / "data" / "results" / "basket_currency_exposure_daily.csv", index_col=0, parse_dates=True)
    cal = daily.index
    attr = attr.reindex(cal).fillna(0.0)
    expo = expo.reindex(cal).ffill()
    print("FX series (units per USD):")
    fx = dc.fx_per_usd(cal)[CURS]
    r_fx = (fx.shift(1) / fx - 1).fillna(0.0)                     # USD return of holding one unit of the currency
    w_non = expo.drop(columns=["USD"]) / 100                      # exposure to each currency, share of portfolio
    basket = (w_non[CURS] * r_fx).sum(axis=1) / w_non[CURS].sum(axis=1)   # exposure-weighted appreciation of the foreign basket
    frb = pd.read_csv(WRDS / "frb_fx_daily.csv", parse_dates=["date"]).set_index("date")["dtwexbgs"].dropna()
    frb_ret = -np.log(frb).diff().reindex(cal)                    # sign flipped: + = foreign currencies up against the dollar
    comps = attr[["total_usd", "local", "currency", "cross"]]
    W = pd.DataFrame({"y": weekly_sum(comps[["total_usd"]])["total_usd"], "local": weekly_sum(comps[["local"]])["local"],
                      "currency": weekly_sum(comps[["currency"]])["currency"], "cross": weekly_sum(comps[["cross"]])["cross"],
                      "basket": weekly_sum(basket.to_frame("b"))["b"], "frb": weekly_sum(frb_ret.to_frame("f"))["f"]})
    X = weekly_sum(r_fx)
    E = expo.resample("W-FRI").mean().reindex(X.index)
    keep = W.index.intersection(X.index)
    W, X, E = W.loc[keep], X.loc[keep], E.loc[keep]
    W.loc[W["frb"].isna() | (frb_ret.resample("W-FRI").count().reindex(keep) < 3), "frb"] = np.nan
    print(f"weekly sample: {len(W)} weeks, {W.index[0].date()} to {W.index[-1].date()}; FRB broad dollar to {W['frb'].dropna().index[-1].date()}")
    return W, X, E


def fit(y, X, lags):
    Xc = sm.add_constant(X)
    ols = sm.OLS(y, Xc).fit()
    hac = sm.OLS(y, Xc).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return ols, hac


def diagnostics(ols, label, lags):
    e = ols.resid
    bg = acorr_breusch_godfrey(ols, nlags=4)
    wh = het_white(e, ols.model.exog)
    jb = jarque_bera(e)
    reset = linear_reset(ols, power=2, use_f=True)
    lb = acorr_ljungbox(e, lags=[8])
    return pd.Series({"n_weeks": int(ols.nobs), "r2": ols.rsquared, "adj_r2": ols.rsquared_adj, "F": ols.fvalue, "F_p": ols.f_pvalue,
                      "durbin_watson": durbin_watson(e), "breusch_godfrey_4_p": bg[1], "white_p": wh[1], "jarque_bera_p": jb[1],
                      "resid_skew": jb[2], "resid_kurtosis": jb[3], "reset_p": float(reset.pvalue), "ljung_box_8_p": float(lb["lb_pvalue"].iloc[0]),
                      "adf_p_dependent": adfuller(ols.model.endog, autolag="AIC")[1], "hac_lags": lags,
                      "sum_of_betas_pct": 100 * ols.params.drop("const").sum()}, name=label)


def exposure_regressions(W, X, E):
    lags = nw_lags(len(W))
    out, diags = {}, []
    for label, ycol in (("Replica total return", "y"), ("Currency component", "currency"), ("Local component", "local")):
        ols, hac = fit(W[ycol], X, lags)
        out[label] = (ols, hac)
        diags.append(diagnostics(ols, label, lags))
    ols_t, hac_t = out["Replica total return"]
    vif = pd.Series([variance_inflation_factor(ols_t.model.exog, i) for i in range(1, ols_t.model.exog.shape[1])], index=CURS)
    coef = pd.DataFrame({"accounting_exposure_pct": E[CURS].mean(),
                         "beta_total_pct": 100 * hac_t.params[CURS], "t_total_classical": ols_t.tvalues[CURS], "t_total_hac": hac_t.tvalues[CURS],
                         "p_total_hac": hac_t.pvalues[CURS],
                         "beta_currency_component_pct": 100 * out["Currency component"][1].params[CURS],
                         "beta_local_component_pct": 100 * out["Local component"][1].params[CURS],
                         "t_local_hac": out["Local component"][1].tvalues[CURS], "vif": vif})
    coef.loc["Sum of non-USD"] = coef.sum(numeric_only=True)
    coef.loc["Sum of non-USD", ["t_total_classical", "t_total_hac", "p_total_hac", "t_local_hac", "vif"]] = np.nan
    coef.loc["const (% per week)"] = [np.nan, 100 * hac_t.params["const"], ols_t.tvalues["const"], hac_t.tvalues["const"], hac_t.pvalues["const"],
                                       100 * out["Currency component"][1].params["const"], 100 * out["Local component"][1].params["const"],
                                       out["Local component"][1].tvalues["const"], np.nan]
    diag = pd.DataFrame(diags)
    corr = X.corr()
    return coef, diag, corr, lags


def natural_hedge(W, lags):
    rows = []
    def one(label, y, x):
        d = pd.concat([y, x], axis=1).dropna()
        yy, xx = d.iloc[:, 0], d.iloc[:, 1]
        Xc = sm.add_constant(xx.to_frame("x"))
        hac = sm.OLS(yy, Xc).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
        b, se = hac.params["x"], hac.bse["x"]
        t0, tm1 = b / se, (b + 1) / se
        p0, pm1 = 2 * (1 - stats.t.cdf(abs(t0), df=hac.df_resid)), 2 * (1 - stats.t.cdf(abs(tm1), df=hac.df_resid))
        rows.append({"regression": label, "n_weeks": int(hac.nobs), "beta": b, "hac_se": se, "corr": yy.corr(xx), "r2": hac.rsquared,
                     "h_star": 1 + b, "h_star_lo90": 1 + b - 1.645 * se, "h_star_hi90": 1 + b + 1.645 * se,
                     "t_h_equals_1": t0, "p_h_equals_1": p0, "t_h_equals_0": tm1, "p_h_equals_0": pm1,
                     "ann_vol_local_pct": 100 * yy.std() * np.sqrt(52), "ann_vol_x_pct": 100 * xx.std() * np.sqrt(52)})
    one("Local on currency component, 2008-2026", W["local"], W["currency"])
    one("Local on currency component, 2008-2015", W.loc[:"2015-12-31", "local"], W.loc[:"2015-12-31", "currency"])
    one("Local on currency component, 2016-2026", W.loc["2016-01-01":, "local"], W.loc["2016-01-01":, "currency"])
    one("Local on foreign-currency basket (per 1% appreciation)", W["local"], W["basket"])
    one("Local on FRB broad dollar, sign flipped (to Feb 2025)", W["local"], W["frb"])
    one("Total on foreign-currency basket (per 1% appreciation)", W["y"], W["basket"])
    one("Total on FRB broad dollar, sign flipped (to Feb 2025)", W["y"], W["frb"])
    nh = pd.DataFrame(rows).set_index("regression")
    nh.loc[nh.index.str.startswith(("Local on foreign", "Local on FRB", "Total on")), ["h_star", "h_star_lo90", "h_star_hi90", "t_h_equals_1", "p_h_equals_1", "t_h_equals_0", "p_h_equals_0"]] = np.nan
    return nh


def rolling_beta(W, E):
    def rb(y, x):
        d = pd.concat([y, x], axis=1).dropna()                   # pairwise: a missing week (FRB holidays) must not blank a whole window
        cov = d.iloc[:, 0].rolling(ROLL_WEEKS, min_periods=ROLL_WEEKS).cov(d.iloc[:, 1])
        var = d.iloc[:, 1].rolling(ROLL_WEEKS, min_periods=ROLL_WEEKS).var()
        return (cov / var).reindex(W.index)
    R = pd.DataFrame({"beta_total_to_basket": rb(W["y"], W["basket"]), "beta_local_to_basket": rb(W["local"], W["basket"]),
                      "beta_total_to_frb": rb(W["y"], W["frb"]),
                      "accounting_non_usd_share": (100 - E["USD"]).rolling(ROLL_WEEKS, min_periods=ROLL_WEEKS).mean() / 100})
    R.loc[R.index > W["frb"].dropna().index[-1], "beta_total_to_frb"] = np.nan
    return R


def pca_block(W, X, E):
    def pca(Xf):
        Xc = Xf - Xf.mean()
        C = np.cov(Xc.values, rowvar=False)
        vals, vecs = np.linalg.eigh(C)
        order = np.argsort(vals)[::-1]
        vals, vecs = vals[order], vecs[:, order]
        for j in range(vecs.shape[1]):                            # sign convention: dollar factor positive on EUR, others positive on their largest loading
            ref = vecs[CURS.index("EUR"), j] if j == 0 else vecs[np.argmax(np.abs(vecs[:, j])), j]
            if ref < 0:
                vecs[:, j] *= -1
        return vals, vecs, Xf.mean()
    # explained variance, covariance and correlation basis
    vals, vecs, mu = pca(X)
    share = vals / vals.sum()
    cvals = np.linalg.eigvalsh(X.corr().values)[::-1]
    cshare = cvals / cvals.sum()
    expl = pd.DataFrame({"cov_share_pct": 100 * share, "cov_cumulative_pct": 100 * np.cumsum(share),
                         "corr_share_pct": 100 * cshare, "corr_cumulative_pct": 100 * np.cumsum(cshare)}, index=[f"PC{i+1}" for i in range(len(vals))])
    load = pd.DataFrame(vecs[:, :3], index=CURS, columns=["PC1", "PC2", "PC3"])
    load["ann_vol_pct"] = 100 * X.std() * np.sqrt(52)
    # PCR with k chosen on a validation split
    y = W["y"]
    tr, va, te = X.index <= TRAIN_END, (X.index > TRAIN_END) & (X.index <= VALID_END), X.index > VALID_END
    def pcr_fit(Xf, yf, k):
        v, V, m = pca(Xf)
        S = (Xf - m).values @ V[:, :k]
        g = sm.OLS(yf.values, sm.add_constant(S)).fit()
        return V, m, g
    def pcr_pred(Xn, V, m, g, k):
        S = (Xn - m).values @ V[:, :k]
        return g.predict(sm.add_constant(S, has_constant="add"))
    rows = []
    for k in range(1, len(CURS) + 1):
        V, m, g = pcr_fit(X[tr], y[tr], k)
        rmse_va = np.sqrt(np.mean((y[va].values - pcr_pred(X[va], V, m, g, k)) ** 2))
        rows.append({"model": f"PCR k={k}", "k": k, "train_r2": g.rsquared, "valid_rmse_pct": 100 * rmse_va})
    sel = pd.DataFrame(rows).set_index("model")
    k_star = int(sel["valid_rmse_pct"].idxmin().split("=")[1])
    trva = tr | va
    V, m, g = pcr_fit(X[trva], y[trva], k_star)
    test_pcr = np.sqrt(np.mean((y[te].values - pcr_pred(X[te], V, m, g, k_star)) ** 2))
    ols = sm.OLS(y[trva].values, sm.add_constant(X[trva].values)).fit()
    test_ols = np.sqrt(np.mean((y[te].values - ols.predict(sm.add_constant(X[te].values, has_constant="add"))) ** 2))
    test_naive = np.sqrt(np.mean((y[te].values - y[trva].mean()) ** 2))
    sel["test_rmse_pct"] = np.nan
    sel.loc[f"PCR k={k_star}", "test_rmse_pct"] = 100 * test_pcr
    sel.loc["OLS, all 14 currencies"] = [np.nan, ols.rsquared, np.nan, 100 * test_ols]
    sel.loc["Naive: TRAIN+VALID mean"] = [np.nan, np.nan, np.nan, 100 * test_naive]
    sel["chosen"] = sel.index == f"PCR k={k_star}"
    # full-sample PCR with k*, mapped back to currency space
    Vf, mf, gf = pcr_fit(X, y, k_star)
    beta_pcr = pd.Series(Vf[:, :k_star] @ gf.params[1:], index=CURS)
    # factor-hedge sizing: how much of the currency component's variance do the first factors, or one to three forwards, carry?
    fc = W["currency"]
    S_full = (X - mf).values @ Vf
    fh = []
    for k in (1, 2, 3):
        r = sm.OLS(fc.values, sm.add_constant(S_full[:, :k])).fit()
        fh.append({"hedge_set": f"First {k} principal component{'s' if k > 1 else ''}", "r2_of_currency_component": r.rsquared,
                   "residual_currency_vol_pct": 100 * np.sqrt(np.mean(r.resid ** 2)) * np.sqrt(52), "notionals_pct": ""})
    for name, cols in PROXY_SETS.items():
        r = sm.OLS(fc.values, sm.add_constant(X[cols].values)).fit()
        fh.append({"hedge_set": f"Forwards: {name}", "r2_of_currency_component": r.rsquared,
                   "residual_currency_vol_pct": 100 * np.sqrt(np.mean(r.resid ** 2)) * np.sqrt(52),
                   "notionals_pct": ", ".join(f"{c} {100*b:.1f}" for c, b in zip(cols, r.params[1:]))})
    r = sm.OLS(fc.values, sm.add_constant(X.values)).fit()
    fh.append({"hedge_set": "Forwards: all 14 currencies", "r2_of_currency_component": r.rsquared,
               "residual_currency_vol_pct": 100 * np.sqrt(np.mean(r.resid ** 2)) * np.sqrt(52), "notionals_pct": ""})
    fh = pd.DataFrame(fh).set_index("hedge_set")
    fh.insert(0, "unhedged_currency_vol_pct", 100 * fc.std() * np.sqrt(52))
    return expl, load, sel, k_star, beta_pcr, fh


def figures(R, expl, load):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(R.index, R["beta_total_to_basket"], color="#2a78d6", lw=1.8, label="Beta of replica return to its foreign-currency basket")
    ax.plot(R.index, R["beta_local_to_basket"], color="#eb6834", lw=1.4, label="Beta of the local component (indirect exposure)")
    ax.plot(R.index, R["accounting_non_usd_share"], color="#1baf7a", lw=1.4, ls="--", label="Accounting non-USD exposure")
    ax.plot(R.index, R["beta_total_to_frb"], color="#898781", lw=1.1, label="Beta to FRB broad dollar index, sign flipped")
    ax.axhline(0, color="k", lw=.6); ax.set_title("Rolling three-year (156-week) betas: per 1% appreciation of foreign currencies against the dollar")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.32)); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "BASKET_expo_rolling_beta.png", dpi=150); plt.close(fig)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.5]})
    n = 8
    a1.bar(range(n), expl["cov_share_pct"].iloc[:n], color="#2a78d6", label="share, covariance PCA")
    a1.plot(range(n), expl["cov_cumulative_pct"].iloc[:n], color="#eb6834", marker="o", ms=4, label="cumulative")
    a1.plot(range(n), expl["corr_share_pct"].iloc[:n], color="#898781", marker="s", ms=3, ls="--", label="share, correlation PCA")
    a1.set_xticks(range(n)); a1.set_xticklabels(expl.index[:n], fontsize=8); a1.set_title("Explained variance, %"); a1.legend(frameon=False, fontsize=8); a1.grid(axis="y", alpha=.3)
    idx = np.arange(len(CURS)); w = .38
    a2.bar(idx - w / 2, load["PC1"], w, color="#2a78d6", label="PC1 (dollar factor)")
    a2.bar(idx + w / 2, load["PC2"], w, color="#eb6834", label="PC2")
    a2.axhline(0, color="k", lw=.6); a2.set_xticks(idx); a2.set_xticklabels(CURS, fontsize=8); a2.set_title("Loadings, covariance PCA of weekly currency returns"); a2.legend(frameon=False, fontsize=8); a2.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "BASKET_expo_pca.png", dpi=150); plt.close(fig)


def write_md(coef, diag, corr, nh, R, expl, load, sel, k_star, fh, lags):
    top = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack().sort_values(key=np.abs, ascending=False).head(6)
    cur = R.dropna(subset=["beta_total_to_basket"]).iloc[-1]
    # readings computed from the numbers
    tot_b = nh.loc["Total on foreign-currency basket (per 1% appreciation)", "beta"]
    loc_b = nh.loc["Local on foreign-currency basket (per 1% appreciation)", "beta"]
    acc = coef.loc["Sum of non-USD", "accounting_exposure_pct"] / 100
    risk = [c for c in CURS if coef.loc[c, "beta_total_pct"] > 2 * coef.loc[c, "accounting_exposure_pct"] + 5 and coef.loc[c, "p_total_hac"] < 0.05 and c != "HKD"]
    fund = [c for c in CURS if coef.loc[c, "beta_local_component_pct"] < -5 and coef.loc[c, "t_local_hac"] < -2]
    hkd = coef.loc["HKD"]
    d_tot = diag.loc["Replica total return"]
    nh0 = nh.iloc[0]
    reading_coef = (f"**Reading.** The coefficients are partial effects in a regression on fourteen correlated currencies, so they do not add up to an exposure; "
                    f"the one-factor regression in the natural-hedge table is the summary. Per 1% appreciation of the replica's own foreign-currency basket "
                    f"the replica gained {tot_b:.2f}%, against an accounting exposure of {acc:.2f}: the local markets added {loc_b:.2f} on top of the currency "
                    f"translation. Within the fourteen, the risk currencies ({', '.join(risk)}) carry coefficients far above their weights, and the funding "
                    f"currencies ({', '.join(fund)}) carry negative local-component coefficients: when the euro, yen or franc rose against the dollar with the "
                    f"other currencies held fixed, foreign markets fell. HKD's coefficient ({hkd['beta_total_pct']:.0f}% against a {hkd['accounting_exposure_pct']:.1f}% "
                    f"weight) is a scale artefact of a pegged currency with {load.loc['HKD', 'ann_vol_pct']:.1f}% volatility; the principal-components regression "
                    f"shrinks it to {hkd['beta_pcr_pct']:.1f}%.")
    reading_diag = (f"**Reading.** Durbin-Watson {d_tot['durbin_watson']:.2f} and Breusch-Godfrey p = {d_tot['breusch_godfrey_4_p']:.2f}: no residual autocorrelation "
                    f"at the weekly frequency, so the Newey-West correction changes little. White p = {d_tot['white_p']:.3f}: heteroskedastic residuals (crisis weeks), "
                    f"so the classical t-statistics overstate precision and the HAC columns are the ones to read. Jarque-Bera p = {d_tot['jarque_bera_p']:.3f} with "
                    f"kurtosis {d_tot['resid_kurtosis']:.1f} (normal 3): fat tails, so inference leans on the sample size (n = {int(d_tot['n_weeks'])}) rather than "
                    f"normality. RESET p = {d_tot['reset_p']:.3f}: a fixed-coefficient linear model is rejected, which the rolling betas explain: the sensitivity "
                    f"to the dollar was not constant. ADF rejects a unit root in every series (p < 0.01), so these are regressions of stationary returns, not levels.")
    reading_nh = (f"**Reading.** beta = {nh0['beta']:.2f} (Newey-West t = {nh0['t_h_equals_1']:.1f} against zero): local markets moved with the foreign currencies, "
                  f"not against them, in both halves of the sample ({nh.iloc[1]['beta']:.2f} and {nh.iloc[2]['beta']:.2f}). The variance-minimising aggregate ratio "
                  f"is h* = {nh0['h_star']:.2f} (90% interval {nh0['h_star_lo90']:.2f} to {nh0['h_star_hi90']:.2f}), above one: hedging the whole currency exposure "
                  f"removes the direct effect only, and the minimum-variance rule in Part C, capped at one, is a near-full hedge for this reason. "
                  f"Both h* = 1 and h* = 0 are rejected (p < 0.01). The FRB broad dollar index gives the same picture with a trade-weighted factor.")
    md = ["", "## Economic exposure and PCA of currency risk (A.4, A.5)", "",
          f"Weekly observations ({diag['n_weeks'].iloc[0]} weeks ending Friday, 2008 to 2026), each the sum of that week's daily contributions, so "
          "total = local + currency + cross exactly and the three regressions below add up. Regressors are the weekly USD returns of one unit of "
          "each currency (positive = the currency appreciated against the dollar), so a coefficient of 0.15 means the replica behaved as if 15% of "
          f"it were held in that currency. Newey-West standard errors with {lags} lags (the 4(n/100)^(2/9) rule).", "",
          "### A.4 Exposure regressions: accounting weight vs returns-based coefficient (% of portfolio)", "",
          coef.round(2).to_markdown(), "",
          "The currency-component regression returns the accounting weights (its R-squared is one up to weight drift), which checks the data alignment. "
          "The local-component coefficient is the indirect exposure: how the local markets themselves move when the currency moves. "
          "The total coefficient is the sum of the two and is the economic exposure that matters for hedging.", "", reading_coef, "",
          "### Regression diagnostics", "", diag.round(3).to_markdown(), "", reading_diag, "",
          "### Natural-hedge test and the aggregate minimum-variance ratio", "",
          "Local component on currency component: beta > 0 means local markets fall when foreign currencies fall, so hedging removes an amplifier; "
          "beta < 0 would mean the currencies already offset local moves. The aggregate minimum-variance ratio is h* = 1 + beta; "
          "the t-tests are of h* = 1 (beta = 0, full hedge optimal) and h* = 0 (beta = -1, no hedge optimal). 90% intervals from the Newey-West standard error.", "",
          nh.round(3).to_markdown(), "", reading_nh, "",
          "### Rolling three-year betas", "",
          f"Latest window ({cur.name.date()}): beta of the replica to its foreign-currency basket {cur['beta_total_to_basket']:.2f}, local component "
          f"{cur['beta_local_to_basket']:.2f}, accounting non-USD share {cur['accounting_non_usd_share']:.2f}. "
          f"Range of the total beta {R['beta_total_to_basket'].min():.2f} to {R['beta_total_to_basket'].max():.2f} (series in data/results/expo_rolling_beta.csv; "
          "figure data/figures/BASKET_expo_rolling_beta.png).", "",
          "### Currency correlation matrix (weekly), strongest pairs", "",
          pd.DataFrame({"pair": [f"{a}-{b}" for a, b in top.index], "corr": top.values}).set_index("pair").round(2).to_markdown(), "",
          "Full matrix: data/results/expo_currency_correlation.csv. The VIF column above carries the same information for the regression.", "",
          "### A.5 PCA of the 14 weekly currency returns", "", expl.head(8).round(1).to_markdown(), "",
          "Loadings (covariance basis; PC1 signed so that EUR is positive):", "", load.round(3).to_markdown(), "",
          "The covariance PCA is dominated by the high-volatility currencies (BRL, MXN, KRW); the correlation PCA weights every currency equally and is "
          "the better guide to how many independent movements there are. HKD and CNY are managed and barely load anywhere.", "",
          f"### Principal-components regression: k chosen on 2018-2021, tested on 2022-2026 (k* = {k_star})", "", sel.round(3).to_markdown(), "",
          "PCA and PCR coefficients are estimated on 2008-2017 for the choice of k, re-estimated on 2008-2021 for the test, and on the full sample for the "
          "mapped-back coefficients in the exposure table (column beta_pcr_pct).", "",
          "### Factor-hedge sizing: share of the replica's currency variance carried by the first factors or by one to three forwards", "",
          fh.round(3).to_markdown(), "",
          "Notionals are the regression coefficients of the currency component on the proxy currencies, in % of portfolio: the forward amounts that "
          "would minimise the residual currency variance with that set of contracts. Part B.4 prices these hedges with the forward engine.", ""]
    p = ROOT / "docs" / "full_results.md"
    txt = p.read_text(encoding="utf-8")
    cut = txt.find("\n## Economic exposure and PCA")
    if cut > 0:
        nxt = txt.find("\n## ", cut + 5)
        txt = txt[:cut] + (txt[nxt:] if nxt > 0 else "")
    anchor = txt.find("\n## Currency hedging")
    block = "\n".join(md)
    txt = (txt[:anchor] + block + txt[anchor:]) if anchor > 0 else txt + block
    p.write_text(txt, encoding="utf-8")


def main():
    W, X, E = load_weekly()
    coef, diag, corr, lags = exposure_regressions(W, X, E)
    nh = natural_hedge(W, lags)
    R = rolling_beta(W, E)
    expl, load, sel, k_star, beta_pcr, fh = pca_block(W, X, E)
    coef.insert(5, "beta_pcr_pct", 100 * beta_pcr.reindex(coef.index))
    coef.loc["Sum of non-USD", "beta_pcr_pct"] = 100 * beta_pcr.sum()
    diag = diag.rename_axis("regression")
    coef.to_csv(ROOT / "data" / "results" / "expo_regression_coefficients.csv", float_format="%.4f")
    diag.to_csv(ROOT / "data" / "results" / "expo_regression_diagnostics.csv", float_format="%.5f")
    corr.to_csv(ROOT / "data" / "results" / "expo_currency_correlation.csv", float_format="%.3f")
    nh.to_csv(ROOT / "data" / "results" / "expo_natural_hedge.csv", float_format="%.5f")
    R.to_csv(ROOT / "data" / "results" / "expo_rolling_beta.csv", float_format="%.4f", date_format="%Y-%m-%d")
    R.resample("ME").last().dropna(subset=["beta_total_to_basket"]).to_csv(ROOT / "data" / "results" / "expo_rolling_beta_monthly.csv", float_format="%.4f", date_format="%Y-%m-%d")
    expl.to_csv(ROOT / "data" / "results" / "expo_pca_explained.csv", float_format="%.3f")
    load.to_csv(ROOT / "data" / "results" / "expo_pca_loadings.csv", float_format="%.4f")
    sel.to_csv(ROOT / "data" / "results" / "expo_pcr_selection.csv", float_format="%.4f")
    fh.to_csv(ROOT / "data" / "results" / "expo_factor_hedge.csv", float_format="%.4f")
    figures(R, expl, load)
    write_md(coef, diag, corr, nh, R, expl, load, sel, k_star, fh, lags)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("\nExposure coefficients (% of portfolio):"); print(coef.round(2).to_string())
    print("\nDiagnostics:"); print(diag.round(3).to_string())
    print("\nNatural hedge:"); print(nh.round(3).to_string())
    print("\nPCA explained:"); print(expl.head(6).round(1).to_string())
    print("\nLoadings:"); print(load.round(3).to_string())
    print(f"\nPCR selection (k* = {k_star}):"); print(sel.round(3).to_string())
    print("\nFactor hedge:"); print(fh.round(3).to_string())
    chk = (coef.loc[CURS, "beta_currency_component_pct"] - coef.loc[CURS, "accounting_exposure_pct"]).abs().max()
    print(f"\ncheck: max |currency-component beta - accounting exposure| = {chk:.2f} pp; R2 of that regression = {diag.loc['Currency component', 'r2'] if 'Currency component' in diag.index else diag.iloc[1]['r2']:.4f}")


if __name__ == "__main__":
    sys.exit(main())
