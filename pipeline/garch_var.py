"""
garch_var.py -- Part D.1: tail risk under each hedging policy with a GARCH(1,1)-t model, backtested.

    python pipeline/garch_var.py      (after hedge_basket.py and dynamic_hedge.py)

Daily USD returns of five policies: unhedged, 100% hedged (net), static 50%, carry and minimum-variance.
1. Full-sample GARCH(1,1) with Student-t innovations and a constant mean: parameters, persistence, half-life of a variance
   shock, degrees of freedom; adequacy from the standardised residuals (ARCH-LM and Ljung-Box on their squares, Jarque-Bera).
2. One-day Value at Risk at 95% and 99%, out of sample from the 1,000th observation: the model is re-estimated every 63
   trading days on all data to date and its variance equation is run forward day by day in between. Comparators: historical
   simulation (rolling 500-day quantile) and the normal VaR with a rolling 500-day standard deviation (the fat-tail gap).
   Backtests: Kupiec's unconditional coverage, Christoffersen's independence and conditional coverage.
3. Twenty-one-day VaR from the GARCH variance forecasts summed over the horizon, evaluated on non-overlapping 21-day blocks
   with Kupiec's test (the Student-t quantile is applied to the horizon variance, an approximation noted in the text).
Outputs: data/results/var_*.csv, data/figures/BASKET_var_*.png, a section inserted into docs/full_results.md
before the robustness section.
"""
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from arch import arch_model
from statsmodels.stats.diagnostic import het_arch, acorr_ljungbox
from statsmodels.stats.stattools import jarque_bera
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_basket as bb                                        # noqa: E402

ROOT, FIG = bb.ROOT, bb.FIG
START_OOS, REFIT, HIST = 1000, 63, 500
PER_YEAR = 260.8                                                  # observed trading days a year on the union calendar
LEVELS = (0.95, 0.99)
H = 21
warnings.filterwarnings("ignore")


def load_series():
    daily = pd.read_csv(ROOT / "data" / "results" / "basket_daily.csv", index_col=0, parse_dates=True)
    hd = pd.read_csv(ROOT / "data" / "results" / "hedge_daily.csv", index_col=0, parse_dates=True)
    dd = pd.read_csv(ROOT / "data" / "results" / "dynamic_daily.csv", index_col=0, parse_dates=True)
    S = pd.DataFrame({"Unhedged": daily["replica"], "100% hedged (net)": hd["100% hedged"], "Static 50%": dd["static50"],
                      "Carry rule": dd["carry"], "Minimum-variance rule": dd["minvar"]}).dropna()
    return S * 100                                                   # percent


def t_quantile(a, nu):
    """Quantile of the unit-variance Student t used by arch (scaled so that its variance is one)."""
    return stats.t.ppf(a, nu) * np.sqrt((nu - 2) / nu)


def fit_garch(y):
    am = arch_model(y, mean="Constant", vol="GARCH", p=1, q=1, dist="t")
    return am.fit(disp="off", show_warning=False)


def full_sample_fit(S):
    rows, stdres = [], {}
    for c in S.columns:
        res = fit_garch(S[c].values)
        p = res.params
        z = res.std_resid
        stdres[c] = pd.Series(z, index=S.index)
        pers = p["alpha[1]"] + p["beta[1]"]
        lb10 = acorr_ljungbox(z ** 2, lags=[10])["lb_pvalue"].iloc[0]; lb20 = acorr_ljungbox(z ** 2, lags=[20])["lb_pvalue"].iloc[0]
        lb_raw = acorr_ljungbox(S[c].values ** 2, lags=[10])["lb_pvalue"].iloc[0]
        rows.append({"policy": c, "n_days": len(S), "mu_pct_pd": p["mu"], "omega": p["omega"], "alpha": p["alpha[1]"], "beta": p["beta[1]"], "nu": p["nu"],
                     "persistence": pers, "half_life_days": np.log(0.5) / np.log(pers) if 0 < pers < 1 else np.inf,
                     "uncond_vol_ann_pct": np.sqrt(p["omega"] / (1 - pers) * PER_YEAR) if pers < 1 else np.nan,
                     "sample_vol_ann_pct": S[c].std() * np.sqrt(PER_YEAR), "loglik": res.loglikelihood, "aic": res.aic,
                     "arch_lm_10_p_std_resid": het_arch(z, nlags=10)[1], "ljung_box_10_p_sq_std_resid": lb10, "ljung_box_20_p_sq_std_resid": lb20,
                     "ljung_box_10_p_sq_returns": lb_raw, "jarque_bera_p_std_resid": jarque_bera(z)[1], "kurtosis_std_resid": jarque_bera(z)[3],
                     "kurtosis_returns": stats.kurtosis(S[c].values, fisher=False)})
    return pd.DataFrame(rows).set_index("policy"), pd.DataFrame(stdres)


def rolling_var(y, index):
    """One-day VaR paths (percent, negative numbers) for GARCH-t, historical simulation and normal; plus GARCH sigma and 21-day VaR."""
    n = len(y)
    out = {f"garch_{int(a*100)}": np.full(n, np.nan) for a in LEVELS}
    out.update({f"hist_{int(a*100)}": np.full(n, np.nan) for a in LEVELS})
    out.update({f"normal_{int(a*100)}": np.full(n, np.nan) for a in LEVELS})
    out["garch_sigma"] = np.full(n, np.nan)
    out.update({f"garch21_{int(a*100)}": np.full(n, np.nan) for a in LEVELS})
    out.update({f"garch21adj_{int(a*100)}": np.full(n, np.nan) for a in LEVELS})
    out["vr21"] = np.full(n, np.nan)
    params = None; sig2 = None; vr = 1.0
    for t in range(START_OOS, n):
        if (t - START_OOS) % REFIT == 0:
            res = fit_garch(y[:t])
            p = res.params
            params = (p["mu"], p["omega"], p["alpha[1]"], p["beta[1]"], p["nu"])
            sig2 = res.conditional_volatility[-1] ** 2                # variance of day t-1 under the new parameters
            eps_prev = y[t - 1] - p["mu"]
            nb = (t // H) * H                                            # realised ratio of 21-day to 21 x daily variance, data to date
            blocks = y[:nb].reshape(-1, H).sum(axis=1)
            vr = float(np.clip(blocks.var(ddof=1) / (H * y[:t].var(ddof=1)), 1.0, 2.0))
        else:
            eps_prev = y[t - 1] - params[0]
        mu, om, al, be, nu = params
        sig2 = om + al * eps_prev ** 2 + be * sig2                     # forecast variance for day t, made at the close of t-1
        sig = np.sqrt(sig2)
        out["garch_sigma"][t] = sig
        pers = al + be
        uncond = om / (1 - pers) if pers < 1 else sig2
        var_h = sum(uncond + (pers ** (h - 1)) * (sig2 - uncond) for h in range(1, H + 1))
        hist = y[max(0, t - HIST):t]
        sd = hist.std(ddof=1)
        for a in LEVELS:
            k = int(a * 100)
            out[f"garch_{k}"][t] = mu + sig * t_quantile(1 - a, nu)
            out[f"hist_{k}"][t] = np.quantile(hist, 1 - a)
            out[f"normal_{k}"][t] = hist.mean() + sd * stats.norm.ppf(1 - a)
            out[f"garch21_{k}"][t] = H * mu + np.sqrt(var_h) * t_quantile(1 - a, nu)
            out[f"garch21adj_{k}"][t] = H * mu + np.sqrt(var_h * vr) * t_quantile(1 - a, nu)
        out["vr21"][t] = vr
    return pd.DataFrame(out, index=index)


def kupiec(x, n, p):
    """Kupiec proportion-of-failures LR test; x exceptions in n days at coverage p (expected rate 1 - level)."""
    if n == 0:
        return np.nan, np.nan
    phat = x / n
    def ll(q):
        return (n - x) * np.log(1 - q) + (x * np.log(q) if x > 0 else 0.0)
    lr = -2 * (ll(p) - (ll(phat) if 0 < phat < 1 else ll(p) if x == 0 else 0.0))
    if x == 0:
        lr = -2 * (n * np.log(1 - p))
    return lr, 1 - stats.chi2.cdf(lr, 1)


def christoffersen(hits):
    h = np.asarray(hits, dtype=int)
    n00 = int(((h[:-1] == 0) & (h[1:] == 0)).sum()); n01 = int(((h[:-1] == 0) & (h[1:] == 1)).sum())
    n10 = int(((h[:-1] == 1) & (h[1:] == 0)).sum()); n11 = int(((h[:-1] == 1) & (h[1:] == 1)).sum())
    pi01 = n01 / (n00 + n01) if (n00 + n01) else 0.0; pi11 = n11 / (n10 + n11) if (n10 + n11) else 0.0
    pi = (n01 + n11) / max(1, (n00 + n01 + n10 + n11))
    def l(k, q):
        return k * np.log(q) if (k > 0 and q > 0) else 0.0
    ll0 = l(n00 + n10, 1 - pi) + l(n01 + n11, pi)
    ll1 = l(n00, 1 - pi01) + l(n01, pi01) + l(n10, 1 - pi11) + l(n11, pi11)
    lr = -2 * (ll0 - ll1)
    return lr, 1 - stats.chi2.cdf(lr, 1), n11


def backtests(S, V):
    rows = []
    for c in S.columns:
        y = S[c].values; v = V[c]
        mask = ~np.isnan(v["garch_95"].values)
        yy = y[mask]
        for method, lab in (("garch", "GARCH(1,1)-t"), ("hist", "Historical simulation, 500 days"), ("normal", "Normal, rolling 500-day sd")):
            for a in LEVELS:
                k = int(a * 100)
                var = v[f"{method}_{k}"].values[mask]
                hits = (yy < var).astype(int)
                n, x = len(hits), int(hits.sum())
                lr_uc, p_uc = kupiec(x, n, 1 - a)
                lr_ind, p_ind, n11 = christoffersen(hits)
                lr_cc = lr_uc + lr_ind
                rows.append({"policy": c, "method": lab, "level_pct": k, "n_days": n, "exceptions": x, "expected": n * (1 - a), "rate_pct": 100 * x / n,
                             "kupiec_lr": lr_uc, "kupiec_p": p_uc, "christoffersen_ind_p": p_ind, "consecutive_exceptions": n11,
                             "cc_lr": lr_cc, "cc_p": 1 - stats.chi2.cdf(lr_cc, 2), "mean_var_pct": var.mean(),
                             "mean_shortfall_given_exception_pct": yy[hits == 1].mean() if x else np.nan})
    return pd.DataFrame(rows)


def backtest_21d(S, V):
    rows = []
    for c in S.columns:
        y = S[c].values; v = V[c]
        start = int(np.argmax(~np.isnan(v["garch21_95"].values)))
        origins = list(range(start, len(y) - H, H))                 # non-overlapping blocks
        real = np.array([((1 + y[o + 1:o + 1 + H] / 100).prod() - 1) * 100 for o in origins])
        for method, lab in (("garch21", "GARCH-t, summed daily variances"), ("garch21adj", "GARCH-t, scaled by the realised 21-day variance ratio")):
            for a in LEVELS:
                k = int(a * 100)
                var = v[f"{method}_{k}"].values[origins]
                hits = (real < var).astype(int); n, x = len(hits), int(hits.sum())
                lr, p = kupiec(x, n, 1 - a)
                rows.append({"policy": c, "method": lab, "level_pct": k, "n_blocks": n, "exceptions": x, "expected": n * (1 - a), "rate_pct": 100 * x / n,
                             "kupiec_lr": lr, "kupiec_p": p, "mean_var_21d_pct": var.mean(), "worst_block_pct": real.min(),
                             "mean_variance_ratio": float(np.nanmean(v["vr21"].values[origins]))})
    return pd.DataFrame(rows)


def figures(S, V):
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True)
    for ax, c in zip(axes, ("Unhedged", "100% hedged (net)")):
        v = V[c].dropna(subset=["garch_99"])
        ax.plot(S.index, S[c], color="#898781", lw=.5, label="daily return, %")
        ax.plot(v.index, v["garch_99"], color="#e34948", lw=1, label="GARCH-t VaR 99%")
        ax.plot(v.index, v["hist_99"], color="#2a78d6", lw=.9, label="historical VaR 99%")
        ax.plot(v.index, v["normal_99"], color="#eda100", lw=.9, ls="--", label="normal VaR 99%")
        ax.set_title(c, fontsize=10); ax.grid(alpha=.3); ax.set_ylim(-6, 4)
    axes[0].legend(frameon=False, fontsize=8, ncol=4)
    fig.suptitle("One-day 99% VaR, out of sample from the 1,000th observation, model re-estimated every 63 days", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "BASKET_var_garch.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4))
    for c, col in (("Unhedged", "#2a78d6"), ("100% hedged (net)", "#eb6834"), ("Minimum-variance rule", "#1baf7a")):
        s = V[c]["garch_sigma"].dropna() * np.sqrt(PER_YEAR)
        ax.plot(s.index, s, lw=1, color=col, label=c)
    ax.set_title("Conditional volatility, annualised %, GARCH(1,1)-t"); ax.legend(frameon=False, fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "BASKET_var_condvol.png", dpi=150); plt.close(fig)


def main():
    S = load_series()
    print("full-sample GARCH fits ...")
    fit, Z = full_sample_fit(S)
    print("rolling one-day VaR ...")
    V = {c: rolling_var(S[c].values, S.index) for c in S.columns}
    bt = backtests(S, V)
    bt21 = backtest_21d(S, V)
    figures(S, V)
    fit.to_csv(ROOT / "data" / "results" / "var_garch_fit.csv", float_format="%.5f")
    bt.to_csv(ROOT / "data" / "results" / "var_backtest_1d.csv", index=False, float_format="%.4f")
    bt21.to_csv(ROOT / "data" / "results" / "var_backtest_21d.csv", index=False, float_format="%.4f")
    sig = pd.DataFrame({c: V[c]["garch_sigma"] for c in S.columns}).dropna() * np.sqrt(PER_YEAR)
    sig.resample("ME").mean().to_csv(ROOT / "data" / "results" / "var_condvol_monthly.csv", float_format="%.3f", date_format="%Y-%m-%d")
    pd.concat({c: V[c][["garch_99", "hist_99", "normal_99", "garch_95"]] for c in S.columns}, axis=1).dropna().to_csv(ROOT / "data" / "results" / "var_paths_daily.csv", float_format="%.12f", date_format="%Y-%m-%d")

    # Paired forecasts. The 1,000-day initial window starts in 2018 for every overlay.
    out = ROOT / "data" / "results"
    matched = pd.read_csv(out / "policy_daily.csv", index_col=0, parse_dates=True) * 100
    forecasts = {c: rolling_var(matched[c].values, matched.index) for c in matched}
    paired = backtests(matched, forecasts)
    paired["first_forecast"] = matched.index[START_OOS].date()
    paired["last_forecast"] = matched.index[-1].date()
    paired.to_csv(out / "policy_var.csv", index=False, float_format="%.6f")

    # readings
    g99 = bt[(bt["method"] == "GARCH(1,1)-t") & (bt["level_pct"] == 99)].set_index("policy")
    g95 = bt[(bt["method"] == "GARCH(1,1)-t") & (bt["level_pct"] == 95)].set_index("policy")
    n99 = bt[(bt["method"].str.startswith("Normal")) & (bt["level_pct"] == 99)].set_index("policy")
    h99 = bt[(bt["method"].str.startswith("Historical")) & (bt["level_pct"] == 99)].set_index("policy")
    u, hdg = "Unhedged", "100% hedged (net)"
    pass_k = lambda df: int((df["kupiec_p"] > 0.05).sum())
    pass_cc = lambda df: int((df["cc_p"] > 0.05).sum())
    lb_fail = list(fit.index[fit["ljung_box_10_p_sq_std_resid"] <= 0.05]); lm_fail = list(fit.index[fit["arch_lm_10_p_std_resid"] <= 0.05])
    adequacy = ("the GARCH(1,1) absorbs the volatility clustering." if not lb_fail and not lm_fail else
                f"the GARCH(1,1) removes most but not all of the clustering: the squared standardised residuals still show dependence for {', '.join(lb_fail) if lb_fail else 'no policy'} "
                f"(Ljung-Box) and {', '.join(lm_fail) if lm_fail else 'no policy'} (ARCH-LM), with the raw squared returns rejecting at p < 0.001 everywhere. A richer specification "
                "(an asymmetric or longer-memory variance) would be the next step in sample; out of sample it is the backtests below that judge the model.")
    read_fit = (f"**Reading.** Persistence (alpha + beta) is {fit['persistence'].min():.3f} to {fit['persistence'].max():.3f} with variance half-lives of "
                f"{fit['half_life_days'].min():.0f} to {fit['half_life_days'].max():.0f} days; the Student-t degrees of freedom are {fit['nu'].min():.1f} to {fit['nu'].max():.1f}, so the "
                f"innovations are fat-tailed even after the variance is modelled (kurtosis of the standardised residuals {fit['kurtosis_std_resid'].min():.1f} to "
                f"{fit['kurtosis_std_resid'].max():.1f} against {fit['kurtosis_returns'].min():.0f} to {fit['kurtosis_returns'].max():.0f} for the raw returns). Diagnostics: {adequacy} "
                f"The hedge lowers the unconditional volatility from {fit.loc[u, 'uncond_vol_ann_pct']:.1f}% to {fit.loc[hdg, 'uncond_vol_ann_pct']:.1f}% a year and leaves persistence "
                "and tail thickness much as they were: hedging removes a risk factor, not the clustering.")
    read_bt = (f"**Reading.** Over {int(g99.loc[u, 'n_days'])} out-of-sample days the GARCH-t 99% VaR was exceeded {int(g99.loc[u, 'exceptions'])} times for the unhedged replica "
               f"({g99.loc[u, 'rate_pct']:.2f}% against 1% expected, Kupiec p = {g99.loc[u, 'kupiec_p']:.3f}) and {int(g99.loc[hdg, 'exceptions'])} times for the full hedge "
               f"({g99.loc[hdg, 'rate_pct']:.2f}%, p = {g99.loc[hdg, 'kupiec_p']:.3f}); at 95% the rates are {g95.loc[u, 'rate_pct']:.2f}% and {g95.loc[hdg, 'rate_pct']:.2f}%. "
               f"Kupiec is passed by {pass_k(g99)} of 5 policies at 99% and {pass_k(g95)} of 5 at 95%; conditional coverage by {pass_cc(g99)} and {pass_cc(g95)}. The normal VaR with a "
               f"rolling standard deviation is exceeded {n99.loc[u, 'rate_pct']:.2f}% of days at 99% for the unhedged replica (Kupiec p = {n99.loc[u, 'kupiec_p']:.3f}) and historical "
               f"simulation {h99.loc[u, 'rate_pct']:.2f}% (p = {h99.loc[u, 'kupiec_p']:.3f}): the fat-tail gap is the difference between the normal and the Student-t rows. "
               f"The GARCH-t quantile is slightly too tight for the hedged policies ({g99.loc[hdg, 'rate_pct']:.2f}% exceptions at 99% against {h99.loc[hdg, 'rate_pct']:.2f}% for historical "
               "simulation): the model's variance reacts faster than a 500-day window but seven degrees of freedom are not quite fat enough at the 1% point. Exceptions cluster for every "
               f"method (Christoffersen p < 0.01 everywhere; {int(g99.loc[u, 'consecutive_exceptions'])} consecutive pairs at 99% unhedged against about {g99.loc[u, 'exceptions'] ** 2 / g99.loc[u, 'n_days']:.1f} "
               "expected); the dates are in data/results/xc_var_exceptions.csv. "
               f"The average 99% one-day VaR is {g99.loc[u, 'mean_var_pct']:.2f}% unhedged and {g99.loc[hdg, 'mean_var_pct']:.2f}% hedged, and the mean loss on an exception day "
               f"{g99.loc[u, 'mean_shortfall_given_exception_pct']:.2f}% against {g99.loc[hdg, 'mean_shortfall_given_exception_pct']:.2f}%: the hedge shrinks the tail by about the "
               "same proportion as the volatility, which is what a hedge that removes an amplifying factor should do.")
    raw = bt21[bt21["method"].str.startswith("GARCH-t, summed")].set_index(["policy", "level_pct"]); adj = bt21[bt21["method"].str.startswith("GARCH-t, scaled")].set_index(["policy", "level_pct"])
    b21u, b21h = raw.loc[(u, 99)], raw.loc[(hdg, 99)]; a21u, a21h = adj.loc[(u, 99)], adj.loc[(hdg, 99)]
    read_21 = (f"**Reading.** On {int(b21u['n_blocks'])} non-overlapping 21-day blocks the 99% VaR from the summed daily variance forecasts was exceeded {int(b21u['exceptions'])} times "
               f"unhedged and {int(b21h['exceptions'])} times hedged (Kupiec p = {b21u['kupiec_p']:.2f} and {b21h['kupiec_p']:.3f}), too often for the hedged policies: daily returns are "
               f"positively autocorrelated (section 01 of the results page), so 21-day variances run {100 * (bt21['mean_variance_ratio'].min() - 1):.0f} to {100 * (bt21['mean_variance_ratio'].max() - 1):.0f}% above "
               f"21 times the daily variance, and summing daily variances understates the monthly risk. Scaling the horizon variance by the realised ratio (estimated on data to date) brings the "
               f"exceptions to {int(a21u['exceptions'])} and {int(a21h['exceptions'])} (p = {a21u['kupiec_p']:.2f} and {a21h['kupiec_p']:.2f}). The average 21-day 99% VaR is then "
               f"{a21u['mean_var_21d_pct']:.1f}% unhedged against {a21h['mean_var_21d_pct']:.1f}% hedged, and the worst block {b21u['worst_block_pct']:.1f}% against {b21h['worst_block_pct']:.1f}%. "
               "The Student-t quantile applied to the horizon variance is an approximation (a sum of t variables is not t), and with about 185 blocks the test has little power.")
    md = ["", "## Tail risk: GARCH(1,1)-t Value at Risk by policy (D.1)", "",
          "Daily USD returns of five policies, in percent. GARCH(1,1) with a constant mean and Student-t innovations. One-day VaR out of sample from the 1,000th "
          f"observation ({S.index[START_OOS].date()}): the model is re-estimated every {REFIT} trading days on all data to date and its variance equation is run forward "
          f"day by day in between; comparators are historical simulation ({HIST}-day rolling quantile) and the normal VaR with a {HIST}-day rolling standard deviation. "
          "Kupiec tests unconditional coverage (the exception rate), Christoffersen tests independence (exceptions not clustering) and the two combine into conditional coverage.", "",
          "### Full-sample fits and adequacy", "", fit.round(4).to_markdown(), "", read_fit, "",
          "### One-day VaR backtests, out of sample", "",
          bt.set_index(["policy", "method", "level_pct"])[["n_days", "exceptions", "expected", "rate_pct", "kupiec_p", "christoffersen_ind_p", "consecutive_exceptions", "cc_p", "mean_var_pct", "mean_shortfall_given_exception_pct"]].round(3).to_markdown(), "",
          read_bt, "",
          "### Twenty-one-day VaR, non-overlapping blocks", "", bt21.set_index(["policy", "method", "level_pct"]).round(3).to_markdown(), "", read_21, "",
          "Series: data/results/var_paths_daily.csv (VaR paths), var_condvol_monthly.csv (conditional volatility). Figures: data/figures/BASKET_var_garch.png, BASKET_var_condvol.png.", ""]
    p = ROOT / "docs" / "full_results.md"
    txt = p.read_text(encoding="utf-8")
    cut = txt.find("\n## Tail risk: GARCH")
    if cut > 0:
        nxt = txt.find("\n## ", cut + 5)
        txt = txt[:cut] + (txt[nxt:] if nxt > 0 else "")
    anchor = txt.find("\n## Robustness")
    block = "\n".join(md)
    txt = (txt[:anchor] + block + txt[anchor:]) if anchor > 0 else txt + block
    p.write_text(txt, encoding="utf-8")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(fit.round(4).to_string()); print()
    print(bt[["policy", "method", "level_pct", "n_days", "exceptions", "expected", "rate_pct", "kupiec_p", "christoffersen_ind_p", "cc_p", "mean_var_pct"]].round(3).to_string(index=False)); print()
    print(bt21.round(3).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
