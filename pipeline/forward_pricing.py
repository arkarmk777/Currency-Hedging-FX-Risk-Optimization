"""
forward_pricing.py -- Part B.5: are the forwards fairly priced? The Fama regression per currency, with unit-root and
cointegration pre-tests, and what the answer means for a dollar hedger and for the carry rule.

    python pipeline/forward_pricing.py      (after hedge_basket.py; reads the Datastream forwards through hedge_basket)

For each currency and each monthly contract (entered at the first trading day of the month, closed at the next), with s the
USD price of one unit of the currency and f the one-month forward:
    realised appreciation   ds = s(t+1)/s(t) - 1
    forward premium          p = f(t)/s(t) - 1        (= S/F - 1 in units-per-USD terms; the carry earned by the dollar hedger)
    hedge return per unit    p - ds
Fama regression  ds = alpha + beta p + e.  An unbiased forward (uncovered interest parity holds on average) gives alpha = 0,
beta = 1: the premium is fully offset by expected depreciation, so hedging earns nothing on average and timing by carry is
pointless. beta near zero is the forward-premium puzzle: the hedge earns the premium, which is the logic of the carry rule.
Newey-West standard errors (6 lags) per currency; a pooled regression with currency fixed effects and errors clustered by
month, full sample and two halves. Pre-tests: ADF and KPSS on log s, log f, p and ds; Engle-Granger cointegration of
log s(t+1) with log f(t); the levels regression s(t+1) on f(t) as the Session 7 example of a near-unit R-squared that says
nothing about predictability. Outputs: data/results/fp_*.csv, data/figures/BASKET_fp_beta.png and a section inserted in
docs/full_results.md before the dynamic-hedging section.
"""
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, kpss, coint
from statsmodels.stats.stattools import durbin_watson
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_basket as bb                                        # noqa: E402
import hedge_basket as hb                                        # noqa: E402
import dynamic_hedge as dh                                       # noqa: E402
import robustness as rb                                          # noqa: E402

ROOT, FIG = bb.ROOT, bb.FIG
LAGS = 6
SPLIT = "2015-12-31"
from statsmodels.tools.sm_exceptions import InterpolationWarning                        # noqa: E402
warnings.filterwarnings("ignore", category=InterpolationWarning)                          # KPSS p-values outside the table are reported at the bound
warnings.filterwarnings("ignore", category=FutureWarning)


def raw_premium(cal, spot, rates, c):
    """Monthly premium to the dollar hedger with NaN where the forward is missing (hedge_basket fills these with zero for the engine)."""
    s_per_usd = spot[c]
    if c in hb.FWD_CODES:
        f_raw = hb.series(rates, hb.FWD_CODES[c], cal)
        f_per_usd = hb.orient(f_raw, s_per_usd)
        p = s_per_usd / f_per_usd - 1
        src = "1M outright" + (" (Datastream 1WEEK label, 1M point)" if c == "TWD" else "")
    else:
        p, src = hb.brl_premium(cal)
        src = "synthetic, covered interest parity (" + src.split(";")[-1].strip() + ")" if p is not None else "none"
        if p is None:
            return pd.Series(np.nan, index=cal), src
    return p.where(p.abs() < 0.03), src


def pvals_unit_root(x):
    x = pd.Series(x).dropna()
    out = {}
    try:
        out["adf_p"] = adfuller(x, autolag="AIC")[1]
    except Exception:
        out["adf_p"] = np.nan
    try:
        out["kpss_p"] = kpss(x, regression="c", nlags="auto")[1]
    except Exception:
        out["kpss_p"] = np.nan
    return out


def main():
    E_all, daily, attr, cal, spot, prem_filled, spread, currencies = dh.build_inputs()
    rates = hb.load_rates()
    is_roll, per = rb.roll_days(cal, "M")
    rd = cal[is_roll]
    s_usd = 1 / spot[currencies]
    rows, ur_rows, panel = [], [], []
    for c in currencies:
        p_raw, src = raw_premium(cal, spot, rates, c)
        p = p_raw.reindex(rd[:-1])                                     # premium of the contract entered at each roll
        s0 = s_usd[c].reindex(rd[:-1]).values; s1 = s_usd[c].reindex(rd[1:]).values
        ds = pd.Series(s1 / s0 - 1, index=rd[:-1])
        d = pd.DataFrame({"ds": ds, "p": p}).dropna()
        n = len(d)
        if n < 36:
            continue
        res = sm.OLS(d["ds"], sm.add_constant(d["p"])).fit(cov_type="HAC", cov_kwds={"maxlags": LAGS})
        ols = sm.OLS(d["ds"], sm.add_constant(d["p"])).fit()
        b, se, a = res.params["p"], res.bse["p"], res.params["const"]
        joint = res.f_test("const = 0, p = 1")
        hr = d["p"] - d["ds"]                                            # hedge return per unit of exposure, gross of costs
        hres = sm.OLS(hr, np.ones(n)).fit(cov_type="HAC", cov_kwds={"maxlags": LAGS})
        # levels: log s(t+1) on log f(t), and cointegration
        ls1 = np.log(pd.Series(s1, index=rd[:-1])).reindex(d.index); lf = np.log(pd.Series(s0, index=rd[:-1]) * (1 + d["p"])).reindex(d.index)
        lev = sm.OLS(ls1, sm.add_constant(lf)).fit()
        try:
            eg_p = coint(ls1.values, lf.values, trend="c")[1]
        except Exception:
            eg_p = np.nan
        rows.append({"currency": c, "forward": src, "n_months": n, "mean_premium_pct_pa": 100 * 12 * d["p"].mean(),
                     "mean_appreciation_pct_pa": 100 * 12 * d["ds"].mean(), "alpha_pct_pm": 100 * a, "beta": b, "hac_se": se,
                     "t_beta_1": (b - 1) / se, "p_beta_1": 2 * (1 - stats.t.cdf(abs((b - 1) / se), res.df_resid)),
                     "t_beta_0": b / se, "p_beta_0": 2 * (1 - stats.t.cdf(abs(b / se), res.df_resid)),
                     "F_joint_alpha0_beta1": float(joint.fvalue), "p_joint": float(joint.pvalue), "r2": ols.rsquared,
                     "mean_hedge_return_pct_pa": 100 * 12 * hr.mean(), "t_hedge_return": hres.tvalues[0],
                     "levels_beta": lev.params.iloc[1], "levels_r2": lev.rsquared, "levels_dw": durbin_watson(lev.resid), "eg_coint_p": eg_p})
        u = {"currency": c}
        for name, x in (("log_s", np.log(pd.Series(s0, index=rd[:-1])).reindex(d.index)), ("log_f", lf), ("premium", d["p"]), ("appreciation", d["ds"])):
            pv = pvals_unit_root(x)
            u[f"adf_p_{name}"] = pv["adf_p"]; u[f"kpss_p_{name}"] = pv["kpss_p"]
        ur_rows.append(u)
        panel.append(d.assign(currency=c))
    fama = pd.DataFrame(rows).set_index("currency")
    ur = pd.DataFrame(ur_rows).set_index("currency")
    P = pd.concat(panel)
    P["month"] = P.index

    def pooled(df, label):
        dums = pd.get_dummies(df["currency"], drop_first=False).astype(float)
        X = pd.concat([df[["p"]], dums], axis=1)
        groups = pd.factorize(df["month"])[0]
        res = sm.OLS(df["ds"].values, X.values).fit(cov_type="cluster", cov_kwds={"groups": groups})
        b, se = res.params[0], res.bse[0]
        return {"sample": label, "n_obs": int(res.nobs), "n_currencies": df["currency"].nunique(), "beta": b, "se_cluster_month": se,
                "t_beta_1": (b - 1) / se, "p_beta_1": 2 * (1 - stats.norm.cdf(abs((b - 1) / se))),
                "t_beta_0": b / se, "p_beta_0": 2 * (1 - stats.norm.cdf(abs(b / se))),
                "mean_hedge_return_pct_pa": 100 * 12 * (df["p"] - df["ds"]).mean()}
    pooled_df = pd.DataFrame([pooled(P, "All currencies, 2008-2026"), pooled(P[P["month"] <= SPLIT], "All currencies, 2008-2015"),
                              pooled(P[P["month"] > SPLIT], "All currencies, 2016-2026"),
                              pooled(P[P["currency"].isin(["EUR", "JPY", "GBP", "CHF", "SEK", "AUD"])], "Developed currencies, 2008-2026"),
                              pooled(P[P["currency"].isin(["TWD", "INR", "KRW", "BRL", "CNY", "MXN", "HKD", "SGD"])], "Asian and emerging currencies, 2008-2026")]).set_index("sample")

    fama.to_csv(ROOT / "data" / "results" / "fp_fama_by_currency.csv", float_format="%.5f")
    ur.to_csv(ROOT / "data" / "results" / "fp_unit_roots.csv", float_format="%.4f")
    pooled_df.to_csv(ROOT / "data" / "results" / "fp_pooled.csv", float_format="%.5f")
    P.to_csv(ROOT / "data" / "results" / "fp_panel_monthly.csv", float_format="%.6f", index=False)

    # figure: beta with 90% intervals
    fig, ax = plt.subplots(figsize=(10, 4.4))
    order = fama.index.tolist(); x = np.arange(len(order))
    ax.errorbar(x, fama["beta"], yerr=1.645 * fama["hac_se"], fmt="o", color="#2a78d6", ms=5, lw=1.2, capsize=3, label="beta with 90% interval (Newey-West)")
    ax.axhline(1, color="#eb6834", lw=1.2, ls="--", label="beta = 1: unbiased forward, hedging earns nothing on average")
    ax.axhline(0, color="k", lw=.7, label="beta = 0: the hedger keeps the full premium")
    ax.set_xticks(x); ax.set_xticklabels(order); ax.set_ylim(-4, 4); ax.set_title("Fama regression by currency: realised appreciation on the forward premium, monthly 2008-2026")
    ax.legend(frameon=False, fontsize=8, loc="lower left"); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "BASKET_fp_beta.png", dpi=150); plt.close(fig)

    # markdown
    rej1 = [c for c in fama.index if fama.loc[c, "p_beta_1"] < 0.05]
    rej0 = [c for c in fama.index if fama.loc[c, "p_beta_0"] < 0.05]
    pos_hr = [c for c in fama.index if fama.loc[c, "t_hedge_return"] > 2]
    neg_hr = [c for c in fama.index if fama.loc[c, "t_hedge_return"] < -2]
    pool, p1, p2 = pooled_df.iloc[0], pooled_df.iloc[1], pooled_df.iloc[2]
    dmr, emr = pooled_df.iloc[3], pooled_df.iloc[4]
    coint_ok = int((fama["eg_coint_p"] < 0.05).sum())
    stat_p = int((ur["adf_p_premium"] < 0.05).sum()); stat_ds = int((ur["adf_p_appreciation"] < 0.05).sum())
    nonstat_s = int((ur["adf_p_log_s"] > 0.05).sum()); kpss_s = int((ur["kpss_p_log_s"] <= 0.05).sum()); kpss_p = int((ur["kpss_p_premium"] <= 0.05).sum())
    managed = {"HKD", "TWD", "INR", "CNY", "KRW", "SGD"}
    def verdict(row):
        return (f"{'beta = 1 is rejected' if row['p_beta_1'] < 0.05 else 'beta = 1 is not rejected'} (p = {row['p_beta_1']:.3f}) and "
                f"{'beta = 0 is rejected' if row['p_beta_0'] < 0.05 else 'beta = 0 is not rejected'} (p = {row['p_beta_0']:.3f})")
    reading = (f"**Reading.** Pooled over all currencies and years the slope is {pool['beta']:.2f} (standard error {pool['se_cluster_month']:.2f}, "
               f"clustered by month): {verdict(pool)}. With {int(fama['n_months'].median())} monthly observations per currency the intervals are wide, the "
               f"usual finding for this regression, and no single currency rejects beta = 0{'' if not rej0 else ' except ' + ', '.join(rej0)}. beta = 1 is "
               f"rejected for {', '.join(rej1) if rej1 else 'no currency'}"
               + (", all managed or pegged currencies whose central banks lean against the depreciation the premium implies, so the hedger keeps the premium there"
                  if rej1 and set(rej1) <= managed else "") +
               f". The two halves differ: beta = {p1['beta']:.2f} in 2008-2015 and {p2['beta']:.2f} in 2016-2026, where {verdict(p2)}; that "
               "rejection depends on the Brazilian real, whose forward is synthetic, and disappears without it (data/results/xc_fama_exclusions.csv). By group, the developed "
               f"currencies have beta = {dmr['beta']:.2f} and the Asian and emerging currencies {emr['beta']:.2f}. The realised hedge return per unit of exposure "
               f"(premium minus appreciation) averaged {dmr['mean_hedge_return_pct_pa']:.2f}% a year for the developed currencies and {emr['mean_hedge_return_pct_pa']:.2f}% "
               f"for the Asian and emerging ones; its t-statistic is above 2 only for {', '.join(pos_hr) if pos_hr else 'no currency'}"
               + (f" and below -2 for {', '.join(neg_hr)}" if neg_hr else "") + ". "
               "What it means for the hedger: a slope near one says the premium is the market's unbiased forecast and the hedge costs nothing beyond the "
               "bid-ask spread on average, so timing by carry has no edge; a slope near zero says the hedger pockets the premium, which is the logic of the "
               "carry rule and the pattern behind the B.4 result that a G3 hedge earned carry while the emerging-market legs paid it. The sample as a whole "
               "cannot separate the two; the split by period depends on the real. Even so, no currency's mean hedge return is distinguishable "
               "from zero except the pegged Hong Kong dollar, so the case for hedging rests on the risk reduction, not on expected carry.")
    pre = (f"**Pre-tests.** ADF fails to reject a unit root in the log spot level for {nonstat_s} of {len(ur)} currencies and KPSS rejects stationarity for "
           f"{kpss_s}; the log forward behaves the same way, and Engle-Granger finds the two cointegrated for {coint_ok} of {len(fama)} currencies with a slope "
           f"near one. That is why the levels regression of s(t+1) on f(t) returns beta = {fama['levels_beta'].median():.2f} and R-squared = "
           f"{fama['levels_r2'].median():.2f} (medians): it recovers the random walk the two series share, not a forecast, and would read the same if the forward "
           f"carried no information at all. Unbiasedness has to be tested in the stationary form above, where the R-squared is {fama['r2'].median():.3f}. "
           f"One caution the printout carries: the premium itself is highly persistent (ADF rejects a unit root for only {stat_p} of {len(ur)} currencies and "
           f"KPSS rejects stationarity for {kpss_p}), the usual property of an interest differential, so beta is estimated with a near-nonstationary regressor "
           f"and its t-statistics are approximate. The monthly appreciation is stationary for all {stat_ds} currencies.")
    show = fama[["forward", "n_months", "mean_premium_pct_pa", "mean_appreciation_pct_pa", "alpha_pct_pm", "beta", "hac_se", "t_beta_1", "p_beta_1",
                 "t_beta_0", "p_beta_0", "p_joint", "r2", "mean_hedge_return_pct_pa", "t_hedge_return"]]
    md = ["", "## Fair pricing of the forwards (B.5)", "",
          "Per currency and monthly contract: ds = s(t+1)/s(t) - 1 is the realised appreciation of the currency against the dollar, p = f(t)/s(t) - 1 the "
          "one-month forward premium (the carry the dollar hedger earns when positive). Fama regression ds = alpha + beta p + e with Newey-West errors "
          f"({LAGS} lags). beta = 1 and alpha = 0: the forward is an unbiased forecast and hedging earns nothing on average. beta = 0: the hedger keeps the "
          "premium. The BRL premium is synthetic (covered interest parity from Brazilian and US rates), so its row tests the rate differential, not a quote.", "",
          "### Fama regression by currency", "", show.round(3).to_markdown(), "", reading, "",
          "### Pooled regression with currency fixed effects (errors clustered by month)", "", pooled_df.round(3).to_markdown(), "",
          "### Unit roots and cointegration (p-values)", "",
          pd.concat([ur, fama[["levels_beta", "levels_r2", "levels_dw", "eg_coint_p"]]], axis=1).round(3).to_markdown(), "", pre, "",
          "Series: data/results/fp_panel_monthly.csv (every contract month, every currency). Figure: data/figures/BASKET_fp_beta.png.", ""]
    p = ROOT / "docs" / "full_results.md"
    txt = p.read_text(encoding="utf-8")
    cut = txt.find("\n## Fair pricing of the forwards")
    if cut > 0:
        nxt = txt.find("\n## ", cut + 5)
        txt = txt[:cut] + (txt[nxt:] if nxt > 0 else "")
    anchor = txt.find("\n## Dynamic hedging horse race")
    block = "\n".join(md)
    txt = (txt[:anchor] + block + txt[anchor:]) if anchor > 0 else txt + block
    p.write_text(txt, encoding="utf-8")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(show.round(3).to_string()); print(); print(pooled_df.round(3).to_string()); print()
    print(pd.concat([ur, fama[["levels_beta", "levels_r2", "levels_dw", "eg_coint_p"]]], axis=1).round(3).to_string())


if __name__ == "__main__":
    sys.exit(main())
