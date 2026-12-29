"""
horse_race_oos.py -- Part C.3 additions: Jensen's alpha of each hedging rule, and a TRAIN/TEST run of the rule parameters.

    python pipeline/horse_race_oos.py      (after dynamic_hedge.py and robustness.py)

Jensen's alpha: monthly excess return of each rule over the 4-week bill regressed on the excess return of the unhedged
replica (the CAPM-style market line of the course), and on the static 50% benchmark; Newey-West errors.
TRAIN/TEST: the thirteen parameter settings of the robustness grid are run on the full sample with the forward engine; for
each rule the setting with the best Sharpe ratio on 2008-2017 is chosen and then scored on 2018-2026 against the base
setting, the static 50% benchmark and the setting that would have been best in the test window (hindsight). The Spearman
rank correlation between the settings' TRAIN and TEST Sharpe ratios says whether the ranking carried over.
Outputs: data/results/hr_*.csv, a section inserted into docs/full_results.md before the robustness section.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_basket as bb                                        # noqa: E402
import dynamic_hedge as dh                                       # noqa: E402
import robustness as rb                                          # noqa: E402
from build_basket import metrics, years_of                      # noqa: E402

ROOT = bb.ROOT
LAGS = 6
TRAIN_END, TEST_START = "2017-12-31", "2018-01-01"
GRID = [("carry", dict(carry_band=0.0025), "carry band 0.25%"), ("carry", dict(carry_band=0.005), "carry band 0.5% (base)"),
        ("carry", dict(carry_band=0.01), "carry band 1.0%"),
        ("trend", dict(trend_days=126), "trend 6m MA"), ("trend", dict(trend_days=189), "trend 9m MA"), ("trend", dict(trend_days=252), "trend 12m MA (base)"),
        ("trend", dict(trend_days=252, trend_mode="ret"), "trend 12m return sign"),
        ("minvar", dict(mv_months=24), "minvar 24m"), ("minvar", dict(mv_months=36), "minvar 36m (base)"), ("minvar", dict(mv_months=60), "minvar 60m"),
        ("blend", dict(blend_w=0.5), "blend 50/50 (base)"), ("blend", dict(blend_w=0.7), "blend 70 carry / 30 trend"), ("blend", dict(blend_w=0.3), "blend 30 carry / 70 trend")]
NAMES = {"unhedged": "Unhedged", "static50": "Static 50% (monthly)", "carry": "Carry", "trend": "Trend (12m MA)", "minvar": "Minimum-variance", "blend": "Carry + trend blend"}


def monthly(x):
    return (1 + x).resample("ME").prod() - 1


def alpha_table(N, rf):
    M = monthly(N); rfm = monthly(rf).reindex(M.index).fillna(0.0)
    rows = []
    for bench, blabel in (("unhedged", "unhedged replica"), ("static50", "static 50%")):
        xb = M[bench] - rfm
        for r in N.columns:
            if r == bench:
                continue
            y = M[r] - rfm
            res = sm.OLS(y, sm.add_constant(xb.to_frame("mkt"))).fit(cov_type="HAC", cov_kwds={"maxlags": LAGS})
            rows.append({"rule": NAMES.get(r, r), "benchmark": blabel, "n_months": int(res.nobs), "alpha_pct_pa": 100 * 12 * res.params["const"],
                         "alpha_nw_t": res.tvalues["const"], "alpha_p": res.pvalues["const"], "beta": res.params["mkt"], "beta_nw_se": res.bse["mkt"],
                         "t_beta_1": (res.params["mkt"] - 1) / res.bse["mkt"], "r2": res.rsquared,
                         "tracking_error_pct_pa": 100 * np.sqrt(12) * res.resid.std(ddof=2)})
    return pd.DataFrame(rows)


def main():
    E_all, daily, attr, cal, spot, prem, spread, currencies = dh.build_inputs()
    E = E_all[currencies]
    s_usd = 1 / spot[currencies]
    rf = daily["CASH"]
    unh = daily["replica"]
    N = pd.read_csv(ROOT / "data" / "results" / "dynamic_daily.csv", index_col=0, parse_dates=True)
    alpha = alpha_table(N, rf)

    # ---- TRAIN/TEST over the parameter grid
    is_roll, per = rb.roll_days(cal, "M")
    first = cal[is_roll]
    def static(h):
        return pd.DataFrame(h, index=first, columns=currencies)
    def segment(ratios, ret):
        dates = ret.index
        increment = rb.hedge_engine(
            ratios.loc[dates[~dates.to_period("M").duplicated()]], E.loc[dates],
            s_usd.loc[dates], prem.loc[dates], spread.loc[dates], dates, underlying=ret
        )[0]
        return ret + increment

    def split_returns(ratios):
        # Both train and evaluation open their first forward at the first close.
        return pd.concat([segment(ratios, unh.loc[:TRAIN_END]), segment(ratios, unh.loc[TEST_START:])])

    base50 = split_returns(static(0.5))
    series = {"static 50%": base50, "unhedged": unh}
    kinds = {}
    for kind, kw, label in GRID:
        R = rb.rule_ratios(kind, E, attr, cal, s_usd, prem, currencies, first, **kw)
        series[label] = split_returns(R)
        kinds[label] = kind
    S = pd.DataFrame(series)
    tr, te = S.loc[:TRAIN_END], S.loc[TEST_START:]
    def sharpe(x):
        ex = x - rf.reindex(x.index).fillna(0)
        return ex.mean() / ex.std() * np.sqrt(len(x) / years_of(x.index))
    def cagr(x):
        return ((1 + x).prod() ** (1 / years_of(x.index)) - 1) * 100
    def excess_t(x, b):
        d = monthly(x) - monthly(b)
        res = sm.OLS(d.values, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": LAGS})
        return d.mean() * 12 * 100, res.tvalues[0], res.pvalues[0]
    var_rows = []
    for label in S.columns:
        var_rows.append({"setting": label, "rule": kinds.get(label, label), "train_cagr_pct": cagr(tr[label]), "train_sharpe": sharpe(tr[label]),
                         "test_cagr_pct": cagr(te[label]), "test_sharpe": sharpe(te[label]), "test_vol_pct": te[label].std() * np.sqrt(len(te) / years_of(te.index)) * 100,
                         "test_excess_vs_static50_pp_pa": excess_t(te[label], te["static 50%"])[0], "test_excess_nw_t": excess_t(te[label], te["static 50%"])[1]})
    V = pd.DataFrame(var_rows).set_index("setting")
    rho, rho_p = stats.spearmanr(V.loc[[l for _, _, l in GRID], "train_sharpe"], V.loc[[l for _, _, l in GRID], "test_sharpe"])
    rows = []
    for kind in ("carry", "trend", "minvar", "blend"):
        labels = [l for k, _, l in GRID if k == kind]
        base = [l for l in labels if "(base)" in l][0]
        chosen = V.loc[labels, "train_sharpe"].idxmax()
        hind = V.loc[labels, "test_sharpe"].idxmax()
        ex_c = excess_t(te[chosen], te["static 50%"]); ex_b = excess_t(te[base], te["static 50%"])
        rows.append({"rule": NAMES[kind], "chosen_on_train": chosen, "train_sharpe_chosen": V.loc[chosen, "train_sharpe"],
                     "test_cagr_chosen_pct": V.loc[chosen, "test_cagr_pct"], "test_sharpe_chosen": V.loc[chosen, "test_sharpe"],
                     "test_excess_chosen_pp_pa": ex_c[0], "test_excess_chosen_nw_t": ex_c[1], "test_excess_chosen_p": ex_c[2],
                     "base_setting": base, "test_sharpe_base": V.loc[base, "test_sharpe"], "test_excess_base_pp_pa": ex_b[0], "test_excess_base_nw_t": ex_b[1],
                     "best_in_test_hindsight": hind, "test_sharpe_hindsight": V.loc[hind, "test_sharpe"]})
    TT = pd.DataFrame(rows).set_index("rule")
    bench = pd.Series({"static50_test_cagr_pct": cagr(te["static 50%"]), "static50_test_sharpe": sharpe(te["static 50%"]),
                       "unhedged_test_cagr_pct": cagr(te["unhedged"]), "unhedged_test_sharpe": sharpe(te["unhedged"]),
                       "spearman_rho_train_vs_test_sharpe_13_settings": rho, "spearman_p": rho_p, "train_months": len(monthly(tr)), "test_months": len(monthly(te))})

    alpha.to_csv(ROOT / "data" / "results" / "hr_alpha.csv", index=False, float_format="%.5f")
    V.to_csv(ROOT / "data" / "results" / "hr_variant_train_test.csv", float_format="%.4f")
    TT.to_csv(ROOT / "data" / "results" / "hr_train_test.csv", float_format="%.4f")
    bench.to_csv(ROOT / "data" / "results" / "hr_train_test_benchmarks.csv", float_format="%.4f", header=["value"])

    au = alpha[alpha["benchmark"] == "unhedged replica"].set_index("rule"); a50 = alpha[alpha["benchmark"] == "static 50%"].set_index("rule")
    sig_u = au[au["alpha_p"] < 0.05].index.tolist(); sig_50 = a50[a50["alpha_p"] < 0.05].index.tolist()
    s50 = au.loc["Static 50% (monthly)"]
    read_alpha = (f"**Reading.** Against the unhedged replica every hedged rule has a beta below one ({au['beta'].min():.2f} to {au['beta'].max():.2f}): hedging removes "
                  f"part of the dollar exposure, which is what the lower volatility shows. The alphas run from {au['alpha_pct_pa'].min():.2f} to {au['alpha_pct_pa'].max():.2f}% a year "
                  f"and are significant at 5% for {', '.join(sig_u) if sig_u else 'no rule'}. The fixed 50% hedge earns one too ({s50['alpha_pct_pa']:.2f}% a year, t = {s50['alpha_nw_t']:.2f}), "
                  "so this alpha is the risk-adjusted value of hedging itself: the currency exposure removed carried a beta but no premium. Against the static 50% "
                  f"benchmark the alphas are {a50['alpha_pct_pa'].min():.2f} to {a50['alpha_pct_pa'].max():.2f}% a year, significant only for "
                  f"{', '.join(f'{r} ({a50.loc[r, 'alpha_pct_pa']:+.2f})' for r in sig_50) if sig_50 else 'no rule'}: "
                  "none of the timing rules adds a return that the CAPM-style line against a fixed hedge does not already explain.")
    read_tt = (f"**Reading.** Choosing each rule's parameter on 2008-2017 and scoring it on 2018-2026 ({int(bench['test_months'])} months): the chosen settings beat "
               f"static 50% in the test window by {TT['test_excess_chosen_pp_pa'].min():.2f} to {TT['test_excess_chosen_pp_pa'].max():.2f} points a year, with Newey-West t from "
               f"{TT['test_excess_chosen_nw_t'].min():.2f} to {TT['test_excess_chosen_nw_t'].max():.2f}; {int((TT['test_excess_chosen_p'] < 0.05).sum())} of 4 is significant. "
               f"The settings chosen on TRAIN were the test-window best for {int((TT['chosen_on_train'] == TT['best_in_test_hindsight']).sum())} of 4 rules, and the Spearman "
               f"correlation between the thirteen settings' TRAIN and TEST Sharpe ratios is {rho:.2f} (p = {rho_p:.2f}). Static 50% itself returned "
               f"{bench['static50_test_cagr_pct']:.2f}% a year in the test window against {bench['unhedged_test_cagr_pct']:.2f}% unhedged. Parameters chosen in sample do not "
               "transfer reliably, and the in-sample excesses of Part C should be read with that discount. "
               f"The carry rule is the exception that proves the point: its test excess is "
               f"{(lambda s: f'{s.min():.2f}' if s.max() - s.min() < 0.01 else f'{s.min():.2f} to {s.max():.2f}')(V.loc[[l for k, _, l in GRID if k == 'carry'], 'test_excess_vs_static50_pp_pa'])} "
               "points a year whichever band is used, so it is not a parameter choice "
               "but the regime of 2018-2026, when US rates sat above euro, yen and sterling rates and hedging them earned carry while the emerging legs paid it, the same "
               "pattern as the G3 hedge of B.4.")
    md = ["", "## Horse race additions: Jensen's alpha and TRAIN/TEST (C.3)", "",
          "### Jensen's alpha of each rule (monthly excess returns over the 4-week bill, Newey-West errors)", "", alpha.round(3).to_markdown(index=False), "", read_alpha, "",
          f"### TRAIN/TEST: parameters chosen on 2008-2017 (Sharpe), scored on 2018-2026", "", TT.round(3).to_markdown(), "",
          bench.round(3).to_frame("value").to_markdown(), "", read_tt, "",
          "All thirteen settings (TRAIN and TEST):", "", V.round(3).to_markdown(), ""]
    p = ROOT / "docs" / "full_results.md"
    txt = p.read_text(encoding="utf-8")
    cut = txt.find("\n## Horse race additions")
    if cut > 0:
        nxt = txt.find("\n## ", cut + 5)
        txt = txt[:cut] + (txt[nxt:] if nxt > 0 else "")
    anchor = txt.find("\n## Robustness")
    block = "\n".join(md)
    txt = (txt[:anchor] + block + txt[anchor:]) if anchor > 0 else txt + block
    p.write_text(txt, encoding="utf-8")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(alpha.round(3).to_string(index=False)); print(); print(TT.round(3).to_string()); print(); print(bench.round(3).to_string()); print(); print(V.round(3).to_string())


if __name__ == "__main__":
    sys.exit(main())
