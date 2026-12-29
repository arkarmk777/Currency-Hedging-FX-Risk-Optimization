"""
dynamic_hedge.py -- horse race of hedging rules on the replica basket (USD base), 1-month forwards, monthly reset, costs charged.

    python pipeline/dynamic_hedge.py        (after build_basket.py, decompose_basket.py, hedge_basket.py)

Rules (hedge ratio per currency, decided at the close of the first trading day of each month with data to that day):
  unhedged      0
  static50      50% of each currency's exposure, reset monthly
  carry         annualised 1M forward premium to the USD hedger: > +0.5% -> 100%; < -0.5% -> 0%; between -> 50%
  trend         spot (USD per unit) below its 12-month moving average (foreign currency weakening) -> 100%; above -> 0%
  minvar        1 + beta, beta from a rolling 36-month regression of the basket's local-currency return on the currency's
                return, window ending at the previous month-end; clipped to [0, 1]. With local and currency returns
                positively correlated for almost every currency, the rule is close to a full hedge in practice.
  blend         average of the carry and trend ratios
Mechanics and costs as in hedge_basket.py (shared build_premiums). Inference: each rule's monthly excess over static50 with
Newey-West (6 lags), and a stationary bootstrap that reuses one set of resampled indices across all rules (paired), with
White's reality-check p-value for the best rule, so the multiplicity of four timing comparisons is accounted for.
Outputs: data/results/dynamic_daily.csv, dynamic_metrics.csv, dynamic_yearly.csv, dynamic_ratios.csv,
  dynamic_avg_ratio_by_currency.csv, dynamic_inference.csv, data/figures/BASKET_dynamic_*.png; appended to the results file
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_basket as bb                                       # noqa: E402
import hedge_basket as hb                                        # noqa: E402
import decompose_basket as dc                                    # noqa: E402
from build_basket import metrics, years_of                      # noqa: E402
from hedge_inference import stationary_bootstrap_idx            # noqa: E402

ROOT, FIG = bb.ROOT, bb.FIG
RULES = ["unhedged", "static50", "carry", "trend", "minvar", "blend"]
NBOOT, SEED = 5000, 20261031


def build_inputs():
    E = pd.read_csv(ROOT / "data" / "results" / "basket_currency_exposure_daily.csv", index_col=0, parse_dates=True) / 100
    daily = pd.read_csv(ROOT / "data" / "results" / "basket_daily.csv", index_col=0, parse_dates=True)
    attr = pd.read_csv(ROOT / "data" / "results" / "basket_attribution_daily.csv", index_col=0, parse_dates=True)
    cal = daily.index
    rates = hb.load_rates()
    spot = dc.fx_per_usd(cal)
    currencies = [c for c in E.columns if c != "USD"]
    prem, spread, spread_bp, flags = hb.build_premiums(cal, spot, rates, currencies)
    return E, daily, attr, cal, spot, prem, spread, currencies


def prev_month_end(d):
    return d.to_period("M").to_timestamp() - pd.Timedelta(days=1)


def signals(E, attr, cal, spot, prem, currencies):
    """Monthly hedge ratios per rule, indexed by the first trading day of each month, using data up to that day."""
    months = pd.Series(cal.to_period("M"), index=cal)
    first = cal[months.ne(months.shift()).values]
    s_usd = 1 / spot[currencies]                                    # USD per unit
    ma = s_usd.rolling(252, min_periods=126).mean()
    m_loc = (1 + attr["local"]).resample("ME").prod() - 1
    m_fx = (1 + s_usd.pct_change().fillna(0)).resample("ME").prod() - 1
    out = {r: pd.DataFrame(index=first, columns=currencies, dtype=float) for r in RULES}
    for d in first:
        prev_m = prev_month_end(d)
        for c in currencies:
            ann_prem = prem.loc[d, c] * 12
            carry = 1.0 if ann_prem > 0.005 else (0.0 if ann_prem < -0.005 else 0.5)
            tr = np.nan if np.isnan(ma.loc[d, c]) else (1.0 if s_usd.loc[d, c] < ma.loc[d, c] else 0.0)
            hist_l = m_loc.loc[:prev_m].iloc[-36:]; hist_f = m_fx[c].loc[:prev_m].iloc[-36:]
            if len(hist_l) >= 24 and hist_f.var() > 0:
                beta = hist_l.cov(hist_f) / hist_f.var()
                mv = float(np.clip(1 + beta, 0, 1))
            else:
                mv = np.nan
            out["unhedged"].loc[d, c] = 0.0
            out["static50"].loc[d, c] = 0.5
            out["carry"].loc[d, c] = carry
            out["trend"].loc[d, c] = 0.5 if np.isnan(tr) else tr
            out["minvar"].loc[d, c] = 0.5 if np.isnan(mv) else mv
            out["blend"].loc[d, c] = 0.5 * carry + 0.5 * (0.5 if np.isnan(tr) else tr)
    return out, first


def run_rule(name, ratios, E, daily, cal, spot, prem, spread, currencies, first):
    from ledger import hedge_engine
    net, pnl, cost, carry = hedge_engine(ratios, E[currencies], 1 / spot[currencies], prem,
                                         spread, cal, underlying=daily["replica"])
    return daily["replica"] + net, pnl.sum(axis=1), cost.sum(axis=1), carry.sum(axis=1), ratios.copy()


def main():
    E, daily, attr, cal, spot, prem, spread, currencies = build_inputs()
    ratios, first = signals(E, attr, cal, spot, prem, currencies)
    rf = daily["CASH"]
    yrs = years_of(cal)
    nets, pnls, costs, ratios_real = {}, {}, {}, {}
    for r in RULES:
        print("running", r)
        net, pnl, cost, carry_s, realised = run_rule(r, ratios[r], E, daily, cal, spot, prem, spread, currencies, first)
        nets[r] = net; pnls[r] = pnl; costs[r] = cost; ratios_real[r] = realised
    N = pd.DataFrame(nets)
    met = pd.DataFrame([metrics(N[r], rf, r) for r in RULES]).set_index("label")
    met["avg_hedge_ratio_pct"] = [100 * (ratios_real[r].mul(E.loc[first, currencies]).sum(axis=1) / E.loc[first, currencies].sum(axis=1)).mean() for r in RULES]
    met["cost_pct_pa"] = [costs[r].sum() / yrs * 100 for r in RULES]
    met["turnover_ratio_change_pp_pm"] = [100 * ratios_real[r].diff().abs().mean().mean() for r in RULES]
    yr = pd.DataFrame({r: ((1 + N[r]).groupby(cal.year).prod() - 1) * 100 for r in RULES})
    for r in RULES:
        if r != "static50":
            yr[f"{r}_vs_static50_pp"] = yr[r] - yr["static50"]
    tot = pd.Series({r: ((1 + N[r]).prod() - 1) * 100 for r in RULES}, name="2008-2026 total")
    yr = pd.concat([yr, tot.to_frame().T])
    avg_ratio_cur = pd.DataFrame({r: ratios_real[r].mean() * 100 for r in RULES}).T

    # ---- inference vs static50: paired bootstrap across rules + reality check for the best rule
    M = (1 + N).resample("ME").prod() - 1
    rfm = ((1 + rf).resample("ME").prod() - 1).reindex(M.index).fillna(0).values
    n = len(M)
    rng = np.random.default_rng(SEED)
    idxs = [stationary_bootstrap_idx(n, 6, rng) for _ in range(NBOOT)]
    def sharpe(z, r_):
        e = z - r_; return e.mean() / e.std(ddof=1) * np.sqrt(12)
    contest = [r for r in RULES if r not in ("static50", "unhedged")]
    rows, boot_ret, boot_sh = [], {}, {}
    u = M["static50"].values
    for r in RULES:
        if r == "static50":
            continue
        h = M[r].values; x = h - u
        res = sm.OLS(x, np.ones(n)).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
        d_ret = np.array([x[ix].mean() * 12 * 100 for ix in idxs])
        d_sh = np.array([sharpe(h[ix], rfm[ix]) - sharpe(u[ix], rfm[ix]) for ix in idxs])
        boot_ret[r] = d_ret; boot_sh[r] = d_sh
        rows.append({"rule": r, "excess_vs_static50_pct_pa": x.mean() * 12 * 100, "hac_t_6lags": res.tvalues[0], "p_value": res.pvalues[0],
                     "boot_p5_pct_pa": np.percentile(d_ret, 5), "boot_p95_pct_pa": np.percentile(d_ret, 95), "share_excess_le_0": (d_ret <= 0).mean(),
                     "sharpe_diff": sharpe(h, rfm) - sharpe(u, rfm), "boot_share_sharpe_le_0": (d_sh <= 0).mean()})
    inf = pd.DataFrame(rows).set_index("rule")
    # White's reality check over the four contestants: centre each rule's bootstrap distribution at zero, take the max per draw
    obs_ret = inf.loc[contest, "excess_vs_static50_pct_pa"]; obs_sh = inf.loc[contest, "sharpe_diff"]
    max_ret = np.max(np.column_stack([boot_ret[r] - boot_ret[r].mean() for r in contest]), axis=1)
    max_sh = np.max(np.column_stack([boot_sh[r] - boot_sh[r].mean() for r in contest]), axis=1)
    rc = {"best_rule_by_excess": obs_ret.idxmax(), "best_excess_pct_pa": obs_ret.max(), "reality_check_p_excess": float((max_ret >= obs_ret.max()).mean()),
          "best_rule_by_sharpe": obs_sh.idxmax(), "best_sharpe_diff": obs_sh.max(), "reality_check_p_sharpe": float((max_sh >= obs_sh.max()).mean()),
          "bonferroni_factor": len(contest)}
    inf["reality_check_p_excess_best"] = rc["reality_check_p_excess"]; inf["reality_check_p_sharpe_best"] = rc["reality_check_p_sharpe"]
    rc_s = pd.Series(rc)

    N.to_csv(ROOT / "data" / "results" / "dynamic_daily.csv", float_format="%.8f", date_format="%Y-%m-%d")
    met.to_csv(ROOT / "data" / "results" / "dynamic_metrics.csv", float_format="%.4f")
    yr.to_csv(ROOT / "data" / "results" / "dynamic_yearly.csv", float_format="%.3f")
    pd.concat({r: ratios_real[r] for r in RULES}, names=["rule", "date"]).to_csv(ROOT / "data" / "results" / "dynamic_ratios.csv", float_format="%.3f")
    avg_ratio_cur.to_csv(ROOT / "data" / "results" / "dynamic_avg_ratio_by_currency.csv", float_format="%.1f")
    inf.to_csv(ROOT / "data" / "results" / "dynamic_inference.csv", float_format="%.4f")
    rc_s.to_csv(ROOT / "data" / "results" / "dynamic_reality_check.csv", header=False)

    nav = (1 + N).cumprod() * 100
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for r in RULES:
        ax.plot(nav.index, nav[r], lw=1.6 if r == "static50" else 1.1, label=r)
    ax.set_yscale("log"); ax.set_title("Hedging rules on the replica, growth of 100 USD, net of costs"); ax.legend(frameon=False, ncol=3); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "BASKET_dynamic_growth.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    agg = pd.DataFrame({r: (ratios_real[r].mul(E.loc[first, currencies]).sum(axis=1) / E.loc[first, currencies].sum(axis=1)) * 100 for r in RULES if r != "unhedged"})
    agg.plot(ax=ax, lw=1.1); ax.set_ylim(-2, 102); ax.set_title("Exposure-weighted hedge ratio by rule, %"); ax.legend(frameon=False, ncol=3); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "BASKET_dynamic_ratios.png", dpi=150); plt.close(fig)

    md = ["", "## Dynamic hedging horse race: unhedged, static 50% (monthly), carry, trend, minimum-variance, carry+trend blend", "",
          "Ratios set monthly per currency with information to that day; same forward mechanics, premiums and transaction costs as the static hedges. "
          "Trend and min-variance default to 50% until their windows fill (12 and 24-36 months). The min-variance rule is a near-full hedge in practice "
          "because local and currency returns are positively correlated for almost every currency against the USD; its Sharpe advantage is therefore "
          "the same structural effect as the 100% hedge, not timing skill. The horse race compares four timing rules with one benchmark, so the inference table "
          "carries a reality-check p-value for the best rule (one set of bootstrap indices shared across rules, max of the centred distributions).", "",
          "### Metrics", "", met.T.to_markdown(), "",
          "### Calendar years (%) and excess over static 50% (pp)", "", yr.round(2).to_markdown(), "",
          "### Average hedge ratio by rule and currency (%)", "", avg_ratio_cur.round(1).to_markdown(), "",
          f"### Inference vs static 50%: monthly excess, Newey-West 6 lags, paired stationary bootstrap {NBOOT:,} resamples", "", inf.round(3).to_markdown(), "",
          "Reality check (best of the four contestants vs static 50%):", "", rc_s.to_frame("value").to_markdown(), ""]
    p = ROOT / "docs" / "full_results.md"
    txt = p.read_text(encoding="utf-8")
    cut = txt.find("\n## Dynamic hedging horse race")
    txt = (txt[:cut] if cut > 0 else txt) + "\n".join(md)
    p.write_text(txt, encoding="utf-8")
    pd.set_option("display.width", 240)
    print(met.T.to_string()); print(yr.round(2).to_string()); print(avg_ratio_cur.round(1).to_string()); print(inf.round(3).to_string()); print(rc_s.to_string())


if __name__ == "__main__":
    sys.exit(main())
