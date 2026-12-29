"""
hedge_inference.py -- is the hedge gain distinguishable from zero? Newey-West t-tests and a stationary block bootstrap.

    python pipeline/hedge_inference.py        (after hedge_basket.py)

Series tested, monthly, net of transaction costs: hedge return = hedged portfolio return - unhedged portfolio return,
for the 40% and 100% hedges. Also the carry and spot-offset components of the 100% hedge (gross).
  * HAC: regress the monthly series on a constant; Newey-West standard errors with 3, 6, 12, 24 and 36 lags. The carry
    component is highly persistent (it follows the rate differential), so its t-statistic depends on the bandwidth; the
    long-lag rows are the honest ones for it.
  * Bootstrap: stationary bootstrap (Politis-Romano, mean block 6 months), 10,000 resamples of the monthly
    (unhedged, hedged, risk-free) triples. Statistics: the arithmetic mean difference (the quantity the HAC test examines),
    the CAGR difference (which also contains the variance-drag effect of lower volatility), the Sharpe difference, the
    volatility ratio and the max-drawdown difference. The volatility ratio and Sharpe difference are reported as interval
    estimates of size: with local and currency returns positively correlated, a hedge lowers variance by construction, so
    "share of resamples below one" is not a test. The drawdown difference on block-resampled paths is descriptive only.
Outputs: data/results/hedge_inference.csv, hedge_bootstrap.csv; appended to docs/full_results.md
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SEED, NBOOT, MEAN_BLOCK = 20261031, 10000, 6
LAGS = (0, 3, 6, 12, 24, 36)


def hac_table(series, label, lags=LAGS):
    rows = []
    x = series.dropna().values
    n = len(x)
    naive_t = x.mean() / (x.std(ddof=1) / np.sqrt(n))
    for L in lags:
        res = sm.OLS(x, np.ones(n)).fit(cov_type="HAC", cov_kwds={"maxlags": L}) if L > 0 else sm.OLS(x, np.ones(n)).fit()
        rows.append({"series": label, "n_months": n, "mean_pct_pa": x.mean() * 12 * 100, "sd_pct_pa": x.std(ddof=1) * np.sqrt(12) * 100,
                     "lags": L if L else "none (iid)", "se_pct_pa": res.bse[0] * 12 * 100, "t_stat": res.tvalues[0],
                     "p_value": res.pvalues[0], "naive_t": naive_t, "acf1": pd.Series(x).autocorr(1)})
    return rows


def stationary_bootstrap_idx(n, mean_block, rng):
    p = 1.0 / mean_block
    idx = np.empty(n, dtype=int)
    i = 0
    while i < n:
        start = rng.integers(0, n)
        length = rng.geometric(p)
        for k in range(length):
            if i >= n:
                break
            idx[i] = (start + k) % n
            i += 1
    return idx


def stats_pair(u, h, rf):
    """annualised stats of unhedged u and hedged h monthly returns (numpy arrays) with the matching risk-free series."""
    def cagr(x):
        return (np.prod(1 + x)) ** (12 / len(x)) - 1
    def sharpe(x):
        ex = x - rf
        return ex.mean() / ex.std(ddof=1) * np.sqrt(12)
    def mdd(x):
        nav = np.cumprod(1 + x); return (nav / np.maximum.accumulate(nav) - 1).min()
    return {"mean_diff_pct_pa": (h - u).mean() * 12 * 100, "cagr_diff_pct_pa": (cagr(h) - cagr(u)) * 100,
            "sharpe_diff": sharpe(h) - sharpe(u), "vol_ratio": h.std(ddof=1) / u.std(ddof=1), "mdd_diff_pp": (mdd(h) - mdd(u)) * 100}


def main():
    d = pd.read_csv(ROOT / "data" / "results" / "hedge_daily.csv", index_col=0, parse_dates=True)
    m = (1 + d).resample("ME").prod() - 1
    m = m[m.index >= "2008-01-31"]
    rf = (1 + pd.read_csv(ROOT / "data" / "results" / "basket_daily.csv", index_col=0, parse_dates=True)["CASH"]).resample("ME").prod().reindex(m.index) - 1
    unh = m["Unhedged"]
    tests = []
    for col in ("40% hedged", "100% hedged"):
        tests += hac_table(m[col] - unh, f"{col} (net) minus unhedged")
    tests += hac_table(m["hedge_pnl_100_gross"], "100% hedge P&L gross")
    tests += hac_table(m["carry_100"], "100% hedge carry component")
    tests += hac_table(m["hedge_pnl_100_gross"] - m["carry_100"], "100% hedge spot-offset component")
    tests += hac_table(-m["cost_100"], "100% hedge transaction cost", lags=(6,))
    for a, b in (("2008", "2015"), ("2016", "2026")):
        sub = (m["100% hedged"] - unh).loc[a:b]
        tests += hac_table(sub, f"100% net minus unhedged, {a}-{b}", lags=(6,))
    T = pd.DataFrame(tests)
    T.to_csv(ROOT / "data" / "results" / "hedge_inference.csv", index=False, float_format="%.4f")

    rng = np.random.default_rng(SEED)
    out = {}
    for col in ("40% hedged", "100% hedged"):
        u, h, r = unh.values, m[col].values, rf.fillna(0).values
        n = len(u)
        base = stats_pair(u, h, r)
        draws = {k: np.empty(NBOOT) for k in base}
        for b in range(NBOOT):
            idx = stationary_bootstrap_idx(n, MEAN_BLOCK, rng)
            s = stats_pair(u[idx], h[idx], r[idx])
            for k in base:
                draws[k][b] = s[k]
        rows = {}
        kind = {"mean_diff_pct_pa": "test statistic (matches HAC)", "cagr_diff_pct_pa": "includes variance drag", "sharpe_diff": "size estimate",
                "vol_ratio": "size estimate (below 1 by construction)", "mdd_diff_pp": "descriptive only"}
        for k in base:
            x = draws[k]
            rows[k] = {"point": base[k], "boot_mean": x.mean(), "boot_sd": x.std(ddof=1), "p5": np.percentile(x, 5), "p50": np.percentile(x, 50),
                       "p95": np.percentile(x, 95), "share_no_benefit": (x >= 1).mean() if k == "vol_ratio" else (x <= 0).mean(), "reading": kind[k]}
        out[col] = pd.DataFrame(rows).T
    B = pd.concat(out, names=["hedge", "statistic"])
    B.to_csv(ROOT / "data" / "results" / "hedge_bootstrap.csv", float_format="%.4f")

    md = ["", "## Inference: HAC t-tests and stationary bootstrap on the monthly hedge return", "",
          f"Monthly series, {len(m)} months, net of transaction costs unless stated. Newey-West standard errors at 3, 6, 12, 24 and 36 lags (the carry "
          f"component is persistent, acf(1) about 0.9, so its long-lag rows are the ones to read); stationary block bootstrap with mean block {MEAN_BLOCK} months, "
          f"{NBOOT:,} resamples of the (unhedged, hedged, risk-free) monthly triples, seed {SEED}. The mean-difference row is the bootstrap counterpart of the HAC "
          "test; the CAGR difference also contains variance drag; the volatility ratio and Sharpe difference are size estimates, not tests (a hedge that removes a "
          "positively correlated component lowers variance by construction); the drawdown difference on block-resampled paths is descriptive.", "",
          "### HAC t-tests", "", T.round(3).to_markdown(index=False), "",
          "### Bootstrap distributions", "", B.round(3).to_markdown(), ""]
    p = ROOT / "docs" / "full_results.md"
    txt = p.read_text(encoding="utf-8")
    cut = txt.find("\n## Inference: HAC t-tests")
    txt = (txt[:cut] if cut > 0 else txt) + "\n".join(md)
    p.write_text(txt, encoding="utf-8")
    pd.set_option("display.width", 220)
    print(T.round(3).to_string(index=False)); print(B.round(3).to_string())


if __name__ == "__main__":
    sys.exit(main())
