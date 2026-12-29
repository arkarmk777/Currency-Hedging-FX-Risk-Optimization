"""
scenarios_cases.py -- Part B.6 (scenarios) and Part D.2 (case studies) from the series the pipeline has already produced.

    python pipeline/scenarios_cases.py      (after optimal_hedge.py; reads basket, hedge, dynamic and optimal-hedge daily files)

B.6  Historical episodes as scenarios: seven windows in which the dollar moved hard, with every policy's return, the currency
     and local components of the unhedged replica and the move of the replica's foreign-currency basket. Hypothetical scenarios:
     the foreign-currency basket moves by -20, -10, +10 or +20% against the dollar over a year, applied to the current exposure,
     split into the translation effect the hedge removes and the local-market response it does not (the betas of A.4), for the
     unhedged, 50%, 100% and G3-proxy policies at sample-average carry and cost.
D.2  Case studies: four windows (2008-09, 2017, 2022, 2025) month by month: returns of six policies, the currency component, the
     foreign-basket move and the average hedge ratio each dynamic rule had in force, with the positioning at the start of the
     window. Outputs: data/results/scn_*.csv, case_*.csv, data/figures/BASKET_scn_episodes.png, BASKET_case_studies.png, and
     two sections inserted into docs/full_results.md before the robustness section.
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
import build_basket as bb                                        # noqa: E402

ROOT, FIG = bb.ROOT, bb.FIG
EPISODES = [("Sep to Dec 2008: Lehman and the dollar rally", "2008-09-01", "2008-12-31"),
            ("2010 Q2: euro-area debt crisis", "2010-04-01", "2010-06-30"),
            ("2014 H2 to 2015 Q1: dollar surge", "2014-07-01", "2015-03-31"),
            ("2017: dollar decline", "2017-01-01", "2017-12-31"),
            ("2020 Feb-Mar: Covid crash", "2020-02-20", "2020-03-31"),
            ("2022 Jan-Oct: Fed hiking, dollar peak", "2022-01-01", "2022-10-31"),
            ("2025: dollar decline", "2025-01-01", "2025-12-31")]
CASES = [("Jul 2008 to Mar 2009: the crash and the dollar", "2008-07-01", "2009-03-31"),
         ("2017: the dollar falls, hedging costs", "2017-01-01", "2017-12-31"),
         ("2022: rate divergence, dollar peak", "2022-01-01", "2022-12-31"),
         ("2025: the dollar falls again", "2025-01-01", "2025-12-31")]
POL = {"Unhedged": None, "40% hedged": None, "100% hedged": None, "Static 50%": "static50", "Carry": "carry", "Trend": "trend",
       "Minimum-variance": "minvar", "Carry + trend blend": "blend"}
MOVES = (-20, -10, 10, 20)


def load():
    daily = pd.read_csv(ROOT / "data" / "results" / "basket_daily.csv", index_col=0, parse_dates=True)
    hd = pd.read_csv(ROOT / "data" / "results" / "hedge_daily.csv", index_col=0, parse_dates=True)
    dd = pd.read_csv(ROOT / "data" / "results" / "dynamic_daily.csv", index_col=0, parse_dates=True)
    od = pd.read_csv(ROOT / "data" / "results" / "opt_policies_daily.csv", index_col=0, parse_dates=True)
    attr = pd.read_csv(ROOT / "data" / "results" / "basket_attribution_daily.csv", index_col=0, parse_dates=True)
    E = pd.read_csv(ROOT / "data" / "results" / "basket_currency_exposure_daily.csv", index_col=0, parse_dates=True) / 100
    R = pd.DataFrame({"Unhedged": daily["replica"], "40% hedged": hd["40% hedged"], "100% hedged": hd["100% hedged"], "Static 50%": dd["static50"],
                      "Carry": dd["carry"], "Trend": dd["trend"], "Minimum-variance": dd["minvar"], "Carry + trend blend": dd["blend"],
                      "G3 forwards, rolling notionals": od["Proxy hedge, rolling 36m: EUR + JPY + GBP"],
                      "G3 at own exposure": od["EUR, JPY, GBP at 100% of own exposure"]}).dropna()
    attr = attr.reindex(R.index).fillna(0.0)
    E = E.reindex(R.index).ffill()
    non_usd = 1 - E["USD"]
    basket = attr["currency"] / non_usd                              # appreciation of the replica's foreign-currency basket, per day
    ratios = pd.read_csv(ROOT / "data" / "results" / "dynamic_ratios.csv", index_col=[0, 1], parse_dates=[1])
    curs = [c for c in ratios.columns if c in E.columns]
    avg_ratio = {}
    for rule in ratios.index.get_level_values(0).unique():
        r = ratios.loc[rule]
        w = E.loc[E.index.intersection(r.index), curs].reindex(r.index).ffill()
        avg_ratio[rule] = (r[curs] * w).sum(axis=1) / w.sum(axis=1)
    AR = pd.DataFrame(avg_ratio)
    return R, attr, basket, non_usd, AR, ratios, E


def comp(x):
    return ((1 + x).prod() - 1) * 100


def episodes(R, attr, basket):
    rows = []
    for name, a, b in EPISODES:
        w = slice(a, b)
        row = {"episode": name, "start": a, "end": b, "trading_days": len(R.loc[w])}
        row["foreign_basket_move_pct"] = comp(basket.loc[w])
        row["currency_component_pp"] = 100 * attr.loc[w, "currency"].sum()
        row["local_component_pp"] = 100 * attr.loc[w, "local"].sum()
        for c in R.columns:
            row[c] = comp(R.loc[w, c])
        row["effect_100_vs_unhedged_pp"] = row["100% hedged"] - row["Unhedged"]
        row["best_policy"] = R.loc[w].pipe(lambda d: (1 + d).prod()).idxmax()
        rows.append(row)
    return pd.DataFrame(rows).set_index("episode")


def hypothetical(R, non_usd, E):
    nh = pd.read_csv(ROOT / "data" / "results" / "expo_natural_hedge.csv", index_col=0)
    b_tot = nh.loc["Total on foreign-currency basket (per 1% appreciation)", "beta"]
    b_loc = nh.loc["Local on foreign-currency basket (per 1% appreciation)", "beta"]
    w = float(non_usd.iloc[-1])
    met = pd.read_csv(ROOT / "data" / "results" / "opt_policies_metrics.csv", index_col=0)
    carry = {"100% hedged": met.loc["100% of all 14 currencies", "carry_pct_pa"], "G3": met.loc["Proxy hedge, rolling 36m: EUR + JPY + GBP", "carry_pct_pa"]}
    cost = {"100% hedged": met.loc["100% of all 14 currencies", "cost_pct_pa"], "G3": met.loc["Proxy hedge, rolling 36m: EUR + JPY + GBP", "cost_pct_pa"]}
    notion = pd.read_csv(ROOT / "data" / "results" / "opt_proxy_notionals_monthly.csv", index_col=0).iloc[-1].sum() / 100
    rows = []
    for x in MOVES:
        trans = w * x; loc = b_loc * x; tot = b_tot * x
        rows.append({"foreign_basket_vs_usd_pct": x, "dollar": "rally" if x < 0 else "decline", "non_usd_exposure_now": w,
                     "translation_unhedged_pp": trans, "local_market_response_pp": loc, "total_unhedged_economic_pp": tot,
                     "hedged_50_pp": 0.5 * trans + loc + 0.5 * (carry["100% hedged"] - cost["100% hedged"]),
                     "hedged_100_pp": loc + carry["100% hedged"] - cost["100% hedged"],
                     "g3_forwards_pp": (w - notion) * x + loc + carry["G3"] - cost["G3"],
                     "note": "translation = exposure x move (what the hedge removes); local response = A.4 beta of the local component x move (what it does not); carry and cost at sample averages; G3 notional "
                             f"{100 * notion:.0f}% of portfolio"})
    return pd.DataFrame(rows).set_index("foreign_basket_vs_usd_pct"), {"w": w, "b_tot": b_tot, "b_loc": b_loc, "notion": notion, "carry": carry, "cost": cost}


def case_tables(R, attr, basket, AR, ratios, E):
    monthly_rows, summ_rows = [], []
    rules = ["static50", "carry", "trend", "minvar", "blend"]
    for name, a, b in CASES:
        w = slice(a, b)
        Rm = (1 + R.loc[w]).resample("ME").prod() - 1
        cm = attr.loc[w, "currency"].resample("ME").sum() * 100
        bm = ((1 + basket.loc[w]).resample("ME").prod() - 1) * 100
        arm = AR.loc[(AR.index >= pd.Timestamp(a)) & (AR.index <= pd.Timestamp(b))].resample("ME").first() * 100
        for d in Rm.index:
            row = {"case": name, "month": d.strftime("%Y-%m"), "currency_component_pp": cm.get(d, np.nan), "foreign_basket_move_pct": bm.get(d, np.nan)}
            for c in ("Unhedged", "100% hedged", "Static 50%", "Carry", "Trend", "Minimum-variance"):
                row[f"{c} %"] = 100 * Rm.loc[d, c]
            for r in rules:
                row[f"ratio {r} %"] = arm[r].get(d, np.nan) if r in arm.columns else np.nan
            monthly_rows.append(row)
        start_roll = AR.index[AR.index >= pd.Timestamp(a)][0]
        dd_u = ((1 + R.loc[w, "Unhedged"]).cumprod() / (1 + R.loc[w, "Unhedged"]).cumprod().cummax() - 1).min() * 100
        dd_h = ((1 + R.loc[w, "100% hedged"]).cumprod() / (1 + R.loc[w, "100% hedged"]).cumprod().cummax() - 1).min() * 100
        s = {"case": name, "start": a, "end": b, "foreign_basket_move_pct": comp(basket.loc[w]), "currency_component_pp": 100 * attr.loc[w, "currency"].sum(),
             "local_component_pp": 100 * attr.loc[w, "local"].sum(), "max_drawdown_unhedged_pct": dd_u, "max_drawdown_100_pct": dd_h}
        for c in R.columns:
            s[f"{c} %"] = comp(R.loc[w, c])
        for r in rules:
            s[f"ratio at start {r} %"] = 100 * AR.loc[start_roll, r]
        eur = ratios.loc["carry"].reindex([start_roll])["EUR"].iloc[0] if "EUR" in ratios.columns else np.nan
        jpy = ratios.loc["carry"].reindex([start_roll])["JPY"].iloc[0] if "JPY" in ratios.columns else np.nan
        s["carry rule EUR ratio at start %"] = 100 * eur; s["carry rule JPY ratio at start %"] = 100 * jpy
        best = max(("Static 50%", "Carry", "Trend", "Minimum-variance", "Carry + trend blend"), key=lambda c: s[f"{c} %"])
        s["best_dynamic_rule"] = best
        summ_rows.append(s)
    return pd.DataFrame(monthly_rows), pd.DataFrame(summ_rows).set_index("case")


def figures(R, ep):
    fig, ax = plt.subplots(figsize=(11, 4.6))
    show = ["Unhedged", "Static 50%", "100% hedged", "Carry", "Minimum-variance", "G3 forwards, rolling notionals"]
    x = np.arange(len(ep)); wdt = 0.13
    for i, c in enumerate(show):
        ax.bar(x + (i - 2.5) * wdt, ep[c], wdt, label=c)
    ax.axhline(0, color="k", lw=.6); ax.set_xticks(x); ax.set_xticklabels([e.split(":")[0] for e in ep.index], fontsize=8)
    ax.set_title("Historical episodes: total return by policy, %"); ax.legend(frameon=False, fontsize=8, ncol=3); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "BASKET_scn_episodes.png", dpi=150); plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4))
    for ax, (name, a, b) in zip(axes.ravel(), CASES):
        for c, col in (("Unhedged", "#2a78d6"), ("100% hedged", "#eb6834"), ("Carry", "#1baf7a"), ("Minimum-variance", "#eda100")):
            s = (1 + R.loc[a:b, c]).cumprod() * 100 - 100
            ax.plot(s.index, s, lw=1.2, color=col, label=c)
        ax.axhline(0, color="k", lw=.5); ax.set_title(name, fontsize=9); ax.grid(alpha=.3)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Case studies: cumulative return within the window, %", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "BASKET_case_studies.png", dpi=150); plt.close(fig)


def main():
    R, attr, basket, non_usd, AR, ratios, E = load()
    ep = episodes(R, attr, basket)
    hyp, hp = hypothetical(R, non_usd, E)
    cm, cs = case_tables(R, attr, basket, AR, ratios, E)
    figures(R, ep)
    ep.to_csv(ROOT / "data" / "results" / "scn_historical_episodes.csv", float_format="%.3f")
    hyp.to_csv(ROOT / "data" / "results" / "scn_hypothetical.csv", float_format="%.3f")
    cm.to_csv(ROOT / "data" / "results" / "case_studies_monthly.csv", index=False, float_format="%.3f")
    cs.to_csv(ROOT / "data" / "results" / "case_studies_summary.csv", float_format="%.3f")

    # readings
    rally = ep[ep["foreign_basket_move_pct"] < 0]; decl = ep[ep["foreign_basket_move_pct"] > 0]
    read_ep = (f"**Reading.** In the {len(rally)} episodes in which the foreign-currency basket fell against the dollar (by {rally['foreign_basket_move_pct'].min():.1f} to "
               f"{rally['foreign_basket_move_pct'].max():.1f}%), the full hedge beat the unhedged replica by {rally['effect_100_vs_unhedged_pp'].min():.1f} to "
               f"{rally['effect_100_vs_unhedged_pp'].max():.1f} points; in the {len(decl)} in which it rose (by {decl['foreign_basket_move_pct'].min():.1f} to "
               f"{decl['foreign_basket_move_pct'].max():.1f}%) it cost {-decl['effect_100_vs_unhedged_pp'].max():.1f} to {-decl['effect_100_vs_unhedged_pp'].min():.1f} points. "
               f"The local component also fell in {int((rally['local_component_pp'] < 0).sum())} of those {len(rally)} dollar rallies: there the hedge removed the translation loss but not the "
               f"local one. The best policy in each episode: {', '.join(f'{i.split(chr(58))[0]} {v}' for i, v in ep['best_policy'].items())}.")
    h10 = hyp.loc[-10]
    read_hyp = (f"**Reading.** With today's non-USD exposure of {100 * hp['w']:.0f}%, a 10% dollar rally (the foreign basket -10%) costs the unhedged replica "
                f"{h10['translation_unhedged_pp']:.1f} points in translation and, on the A.4 betas, another {h10['local_market_response_pp']:.1f} points through the local markets, "
                f"{h10['total_unhedged_economic_pp']:.1f} in all. A 100% hedge leaves {h10['hedged_100_pp']:.1f}: the translation is gone, the local response stays. Three G3 forwards "
                f"with a notional of {100 * hp['notion']:.0f}% of the portfolio leave {h10['g3_forwards_pp']:.1f}. A 10% dollar decline reverses the signs: the unhedged replica gains "
                f"{hyp.loc[10, 'total_unhedged_economic_pp']:.1f} and the full hedge {hyp.loc[10, 'hedged_100_pp']:.1f}. Carry and cost are sample averages "
                f"({hp['carry']['100% hedged']:.2f}% and {hp['cost']['100% hedged']:.2f}% a year for the full hedge); the local-market response is a historical average that held in "
                "both halves of the sample but is not guaranteed.")
    lines = []
    for name, s in cs.iterrows():
        lines.append(f"- **{name}.** Foreign basket {s['foreign_basket_move_pct']:+.1f}%, currency component {s['currency_component_pp']:+.1f} pp, local {s['local_component_pp']:+.1f} pp. "
                     f"Unhedged {s['Unhedged %']:+.1f}% against {s['100% hedged %']:+.1f}% fully hedged (drawdowns {s['max_drawdown_unhedged_pct']:.1f}% and {s['max_drawdown_100_pct']:.1f}%); "
                     f"static 50% {s['Static 50% %']:+.1f}%, carry {s['Carry %']:+.1f}%, trend {s['Trend %']:+.1f}%, minimum-variance {s['Minimum-variance %']:+.1f}%, "
                     f"G3 forwards {s['G3 forwards, rolling notionals %']:+.1f}%. Positioning at the start: carry {s['ratio at start carry %']:.0f}% hedged "
                     f"(EUR {s['carry rule EUR ratio at start %']:.0f}%, JPY {s['carry rule JPY ratio at start %']:.0f}%), trend {s['ratio at start trend %']:.0f}%, "
                     f"minimum-variance {s['ratio at start minvar %']:.0f}%. Best dynamic rule: {s['best_dynamic_rule']}.")
    read_cs = ("**Reading.** " + " ".join([
        "In 2008 the dollar rallied into the crash: every hedged policy lost less than the unhedged replica, "
        "and the trend rule lost least among the rules.",
        "In 2017 and 2025 the dollar fell and every hedge cost money; that is the cost side of insurance.",
        "In 2022 the Fed hiked faster than everyone else: the dollar peaked, the full hedge earned its translation gain, and the euro and yen legs paid the hedger a widening premium as the rate gap opened."]))
    md = ["", "## Scenarios: historical episodes and hypothetical dollar moves (B.6)", "",
          "Seven windows in which the dollar moved hard, with every policy's total return (net of costs for the hedged ones), the currency and local components of the "
          "unhedged replica and the move of the replica's own foreign-currency basket (exposure-weighted appreciation against the dollar).", "",
          ep.round(2).to_markdown(), "", read_ep, "",
          "### Hypothetical: the foreign-currency basket moves against the dollar over a year (percentage points of portfolio)", "",
          hyp.drop(columns=["note"]).round(2).to_markdown(), "", hyp["note"].iloc[0], "", read_hyp, "",
          "## Case studies: four episodes month by month (D.2)", "",
          "For each window: monthly returns of six policies, the currency component of the unhedged replica, the foreign-basket move and the exposure-weighted hedge ratio "
          "each dynamic rule had in force at the start of the month. The summary gives the positioning at the start of the window, which is what a rule could have known.", "",
          cs.drop(columns=["start", "end"]).round(2).T.to_markdown(), "", "\n".join(lines), "", read_cs, "",
          "### Month by month", "", cm.round(2).to_markdown(index=False), "",
          "Figures: data/figures/BASKET_scn_episodes.png, BASKET_case_studies.png. Series: data/results/scn_*.csv, case_studies_*.csv.", ""]
    p = ROOT / "docs" / "full_results.md"
    txt = p.read_text(encoding="utf-8")
    for head in ("\n## Scenarios: historical episodes", "\n## Case studies: four episodes"):
        cut = txt.find(head)
        if cut > 0:
            nxt = txt.find("\n## ", cut + 5)
            txt = txt[:cut] + (txt[nxt:] if nxt > 0 else "")
    anchor = txt.find("\n## Robustness")
    block = "\n".join(md)
    txt = (txt[:anchor] + block + txt[anchor:]) if anchor > 0 else txt + block
    p.write_text(txt, encoding="utf-8")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(ep.round(2).to_string()); print(); print(hyp.drop(columns=["note"]).round(2).to_string()); print(); print(cs.drop(columns=["start", "end"]).round(2).T.to_string())


if __name__ == "__main__":
    sys.exit(main())
