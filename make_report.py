"""Build the README, research note and evidence index from approved summary tables."""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RES = ROOT / "data" / "results"
AUTHORS = "*Foo Weng Khee and Kaung, SMU MQF*"


def read(name):
    return pd.read_csv(RES / (name + ".csv"), index_col=0, keep_default_na=False)


def percent(x):
    return f"{x:.2f}%"


def table(columns, rows):
    return "\n".join(["| " + " | ".join(columns) + " |", "|:--|" + "--:|" * (len(columns) - 1),
                      *["| " + " | ".join(map(str, row)) + " |" for row in rows]])


def render():
    p = read("policy_comparison")
    u, full, fixed, selected = [p.loc[k] for k in ["Unhedged", "Full hedge", "G3 fixed", "Selected three"]]
    trio = ", ".join(selected.currencies.split())
    keep = "share_of_full_monthly_vol_cut_pct"
    saving = 100 * (full.cost_pct_pa - selected.cost_pct_pa)
    inference = read("policy_inference")
    diff = inference.loc["Full hedge minus Unhedged"]
    vs = inference.loc["Selected three minus Full hedge"]
    risk = read("policy_var")
    risk = risk[(risk.method == "GARCH(1,1)-t") & (risk.level_pct == 99)].loc[p.index]
    r = risk.iloc[0]
    nfail = (risk.cc_p < .05).sum()
    rows = [[k, percent(x.cagr_pct), percent(x.monthly_vol_ann_pct), percent(x.max_drawdown_pct),
             f"{100*x.cost_pct_pa:.1f}", f"{x[keep]:.1f}%"] for k, x in p.iterrows()]
    grid = table(["Policy", "CAGR", "Volatility", "Max drawdown", "Cost (bp/yr)", "Risk reduction retained"], rows)
    chart = "![Annualized volatility and modeled annual spread cost for nine policies](data/figures/BASKET_policy_cost.png)"
    summary = f"""From January 2018 through September 2026, a full hedge of 14 foreign currencies lowered annualized volatility from **{percent(u.monthly_vol_ann_pct)} to {percent(full.monthly_vol_ann_pct)}**. A hedge using only **{trio}** reached **{percent(selected.monthly_vol_ann_pct)}**. It retained {selected[keep]:.1f}% of the reduction while saving {saving:.1f} basis points a year in modeled spreads."""
    readme = f"""# How much currency protection can three forwards buy?

{AUTHORS}

This study models a USD portfolio using GIC’s published public-market allocation as a starting point. The positions and results are a research reconstruction. GIC’s actual holdings, trades and performance are unknown.

{summary}

{chart}

The three currencies were selected from 364 combinations using data through December 2017. The separate G3 comparison uses EUR, JPY and GBP, a group chosen after inspecting the sample. All nine policies start with no open contracts and pay modeled spreads from their first roll.

**The main finding is lower risk.** The 90% interval for the full hedge’s annual compound return advantage spans {diff.cagr_lo90:+.2f} to {diff.cagr_hi90:+.2f} percentage points. The 99% GARCH risk model also underestimated extreme losses across the comparison.

[Research note](docs/report.md) · [Results and figures](docs/full_results.md) · [Data and assumptions](docs/data_notes.md) · [Revision history](docs/changes.md)

## Reproduce the published tables

Use Python 3.11 or 3.12 in a fresh environment. These checks work with the aggregate tables in this distribution.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python make_report.py --check
```

Run `python make_report.py` to regenerate the Markdown. For a fresh historical run, supply the eight licensed extracts listed in the data notes, then run `python run_all.py --check-inputs` and `python run_all.py`. This distribution excludes vendor extracts and daily paths. The offline tests cover synthetic trades, quote availability, training cutoffs and agreement among the published results.
"""
    historical = read("hedge_metrics")
    hu, hf = historical.iloc[0], historical.loc["100% hedged (net of costs)"]
    boot = read("hedge_bootstrap").loc["100% hedged"].set_index("statistic")
    ci = boot.loc["cagr_diff_pct_pa"]
    spread = read("xc_spread")
    base = spread.loc["full spread, 30 bp cap (base)"]
    sensitivity = read("robust_C_construction").loc["Start 2009 (drop 2008)"]
    rc = pd.read_csv(RES/"dynamic_reality_check.csv", header=None, index_col=0)[1]
    g3 = p.loc["G3 capped"]
    bridge = read("xc_bridge").value
    corr = read("expo_natural_hedge").iloc[0]["corr"]
    cases = read("scn_historical_episodes")
    periods = cases[cases.index.str.startswith(("2017:", "2022 Jan-Oct"))]
    events = table(["Period", "Unhedged", "Full hedge"], [[x.start+" to "+x.end,percent(x.Unhedged),percent(x["100% hedged"])] for _,x in periods.iterrows()])
    tails = table(["Policy", "Worst 1% mean", "Peak mark loss", "G3 +5% impact¹", "VaR breaches", "Joint p"],
                  [[k, percent(x.es99_daily_pct), percent(x.peak_mtm_loss_pct), percent(x.g3_up5_worst_pct),
                    int(risk.loc[k,"exceptions"]), f"{risk.loc[k,'cc_p']:.4f}"] for k,x in p.iterrows()])
    forecast = read("it_oos_summary")
    carry = forecast.loc["carry (premium)"]
    timing = read("hr_train_test").loc["Carry"]
    pooled = read("xc_fama_exclusions").iloc[0]
    sensitivity_lags = read("xc_toda_yamamoto").loc["full sample"]
    lag_text = ", ".join(f"{int(x.lags)} lags (p = {x.p_value:.3f})" for _,x in sensitivity_lags.iterrows())
    report = f"""# Currency hedging for a GIC-style USD portfolio

{AUTHORS}

## What three contracts bought

{summary}

The three-currency hedge gave up {selected.monthly_vol_ann_pct-full.monthly_vol_ann_pct:.2f} percentage points of volatility protection. Its worst drawdown was {percent(selected.max_drawdown_pct)}, compared with {percent(full.max_drawdown_pct)} for the full hedge. The choice depends on the value of wider coverage versus the cost and operational work of maintaining 11 more forwards.

{chart.replace("](data/", "](../data/")}

## Nine policies over the same {int(u.n_rolls)} months

{grid}

Volatility is the standard deviation of monthly net returns multiplied by √12. CAGR uses elapsed calendar time. Drawdowns use daily portfolio wealth. Costs are sums of paid spread contributions per year. Risk reduction retained divides each volatility decline from unhedged by the decline from full coverage. It measures historical risk reduction. Each strategy’s hedge notional is reported separately.

- **Full and 50%** reset each currency against its own exposure monthly. Every policy starts flat and opens at the first observed close. Currency selection and fitted weights use completed months only.
- **Selected three** minimizes the centered training error in monthly portfolio FX returns over all 364 trios. Nonnegative least squares sets the portfolio fractions, frozen after 2008–2017. This comparison measures performance after the fitting window. The study design itself is retrospective.
- **G3** uses EUR, JPY and GBP. The group was chosen with hindsight. Its fixed weights were fitted through 2017. Rolling regressions use the previous 36 months. Annual fits use an expanding history through the prior December. Capped applies the annual fit but limits each position to its direct exposure every month. EUR rolling uses the same 36-month window with a single predictor.

Fixed G3 retained {fixed[keep]:.1f}% at {100*fixed.cost_pct_pa:.1f} bp per year. The exposure cap on the annual rule reduced retention from {p.loc['G3 annual',keep]:.1f}% to {g3[keep]:.1f}%. A proxy can sell more of one currency than the portfolio owns, creating exposure to relative currency moves.

## How much confidence to place in the result

For full coverage versus unhedged, the monthly volatility ratio was {diff.vol_ratio:.3f} with a 90% interval of {diff.vol_ratio_lo90:.3f} to {diff.vol_ratio_hi90:.3f}. The compound return difference was {diff.cagr_diff_pp_pa:+.2f} percentage points per year with a 90% interval of **{diff.cagr_lo90:+.2f} to {diff.cagr_hi90:+.2f}**. The data support a volatility reduction more clearly than a return advantage.

Against full coverage, the selected trio’s volatility ratio was {vs.vol_ratio:.3f} ({vs.vol_ratio_lo90:.3f} to {vs.vol_ratio_hi90:.3f}). Its annual compound return difference was {vs.cagr_diff_pp_pa:+.2f} points ({vs.cagr_lo90:+.2f} to {vs.cagr_hi90:+.2f}). These paired stationary bootstrap intervals use 10,000 draws with six-month average blocks. Each draw resamples both policies together, conditional on the fitted rules. It does not repeat model selection or adjust for every comparison. Bootstrap CAGR annualizes complete monthly observations, which can differ slightly from elapsed-time CAGR.

[Paired intervals and separate arithmetic-mean tests](../data/results/policy_inference.csv) · [All policy metrics](../data/results/policy_comparison.csv)

## How the hedges can fail

{tails}

¹ The shock raises EUR, JPY and GBP by 5% against USD simultaneously, holding other currencies and local prices flat. The table shows the smallest net impact across actual roll dates. The fixed G3 loss can reach {abs(fixed.g3_up5_worst_pct):.2f}% even though those currencies appreciate. A full hedge offsets the immediate translation move at inception.

The worst 1% mean is the average daily return at or below each policy’s empirical first percentile. Peak mark loss measures the largest negative net mark on an open forward book relative to wealth at entry. It approximates potential liquidity needs under netting. Actual collateral depends on thresholds, haircuts, settlement, funding and intraday prices.

The one-day 99% Student-t GARCH model used an initial 1,000 observations and refitted every 63 observations. From {r.first_forecast} through {r.last_forecast}, it expected {r.expected:.2f} breaches over {int(r.n_days):,} observations per policy and observed {int(risk.exceptions.min())}–{int(risk.exceptions.max())}. For {nfail} of {len(risk)} policies, the forecasts failed the joint test of coverage and independence at the 5% level. The model understated the frequency of extreme losses in this window. The portfolios share the same assets, so the tests are correlated.

[Coverage tests including historical simulation and normal forecasts](../data/results/policy_var.csv)

## What the longer sample adds

The longer reconstruction starts in January 2008. The first allocation was published in September 2008, so the early history uses later information. **Starting in 2009** removes this specific issue. Annualized daily volatility then fell from {percent(sensitivity.unhedged_vol)} to {percent(sensitivity.hedged100_vol)}. These daily estimates use a different frequency from the main table.

Including the financial crisis, annualized monthly volatility fell from {percent(hu.monthly_vol_ann_pct)} to {percent(hf.monthly_vol_ann_pct)}. Weekly local and FX components had correlation {corr:.2f}, so they tended to amplify one another. The full hedge raised observed CAGR from {percent(hu.cagr_pct)} to {percent(hf.cagr_pct)}, with a 90% bootstrap interval for the difference of {ci.p5:+.2f} to {ci.p95:+.2f} points. Opposite dollar moves illustrate why realized gains depend on the period.

{events}

The full-history test compared carry, trend, minimum variance and a carry–trend blend with an exact 50% monthly reset. The best mean excess return came from {rc['best_rule_by_excess']} at {float(rc['best_excess_pct_pa']):+.2f} points per year. A centered bootstrap across all four rules gave p = {float(rc['reality_check_p_excess']):.3f}. This is weak evidence for timing skill.

[Construction checks](../data/results/robust_C_construction.csv) · [Historical episodes](../data/results/scn_historical_episodes.csv) · [Timing rules](../data/results/dynamic_inference.csv) · [Long-sample intervals](../data/results/hedge_bootstrap.csv)

## Do forward premiums forecast exchange rates?

Across {int(pooled.n_obs):,} currency-months, the regression of subsequent currency changes on premiums gave a slope of {pooled.beta:.2f}. With standard errors clustered by month, the data were compatible with both zero (p = {pooled.p_beta_0:.3f}) and one (p = {pooled.p_beta_1:.3f}). Carry alone beat a no-change forecast in {int(carry.beats_rw)} of {int(carry.currencies)} currencies. Its mean root-mean-square error ratio was {carry.mean_rmse_ratio:.3f}, where a ratio below one would favor carry.

One result merits a closer look. The carry setting chosen by training Sharpe earned {timing.test_excess_chosen_pp_pa:+.2f} points per year above the 50% benchmark in the test window (unadjusted arithmetic-mean p = {timing.test_excess_chosen_p:.3f}). This is a single comparison among several rules. An aggregate test of carry predicting the dollar also varied with the lag choice, with {lag_text}. The signal evidence depends on the test specification.

[Currency regressions](../data/results/xc_fama_exclusions.csv) · [Forecast errors](../data/results/it_oos_summary.csv) · [Training selections](../data/results/hr_train_test.csv) · [Lag sensitivity](../data/results/xc_toda_yamamoto.csv)

## Portfolio accounting and costs

At each monthly roll the outgoing hedge settles at the close. The portfolio pays the modeled spread and sets new foreign units from post-cost wealth. Units stay fixed between rolls. Daily returns divide asset gains and forward mark changes less fees by prior combined wealth. Forward points accrue on scheduled weekdays. This approximates interim fair value and omits discounting, collateral interest, funding costs and market impact.

Across the long sample, the arithmetic difference of monthly returns annualizes to {bridge.monthly_compounded_difference_pct_pa:+.3f} points. The components, in percentage points per year, are spot offset ({bridge.spot_offset_pct_pa:+.3f}), carry ({bridge.carry_pct_pa:+.3f}), spread ({bridge.cost_pct_pa:+.3f}), the effect of open marks on invested wealth ({bridge.balance_adjustment_pct_pa:+.3f}) and within-month compounding ({bridge.compounding_across_days_pct_pa:+.3f}). Rounding can affect the sum. This calculation is separate from the compound growth difference.

The full-spread model caps most quotes at 30 bp. KRW exceeded the cap on {int(base.krw_rolls_above_cap)} of {int(base.n_rolls)} rolls. Removing the cap raised the full hedge’s long-sample cost from {100*base.cost_pct_pa:.1f} to {100*spread.loc['full spread, no cap','cost_pct_pa']:.1f} bp per year. Doubling baseline spreads left a CAGR difference of {spread.loc['double spread','gain_vs_unhedged_pp_pa']:+.2f} points.

[Return reconciliation](../data/results/xc_bridge.csv) · [Spread sensitivity](../data/results/xc_spread.csv) · [Portfolio and data assumptions](data_notes.md) · [All results](full_results.md)

The allocation is a stylized public-market reconstruction, with assumed splits, ETF substitutions and a synthetic BRL forward. These results cannot establish GIC’s realized performance or its actual hedging policy.
"""
    groups = {"Portfolio and attribution": ("basket_",), "Exposure and regressions": ("expo_",),
              "Hedge mechanics and inference": ("hedge_",), "Common policy evaluation": ("policy_",),
              "Optimization and proxy sizing": ("opt_",), "Signals and strategy comparisons": ("dynamic_", "hr_"),
              "Currency pricing and prediction": ("fp_", "it_"), "Robustness": ("robust_",),
              "Episodes and shocks": ("case_", "scn_"), "Tail forecasts": ("var_",), "Additional checks": ("xc_",)}
    files = (ROOT/"public_tables.txt").read_text().splitlines()
    contents = ["# Results and figures", "", "[Research note](report.md) · [Data notes](data_notes.md)", "",
                "Each CSV below contains derived research results. The common policy evaluation uses a fresh start in 2018. Longer retrospective tables include the early 2008 allocation assumption."]
    for title, prefixes in groups.items():
        contents.extend(["", "## " + title, ""])
        contents.extend(f"- [{name}](../data/results/{name})" for name in files if name.startswith(prefixes))
    contents.extend(["", "## Figures", ""])
    contents.extend(f"- [{f.stem[7:].replace('_',' ').capitalize()}](../data/figures/{f.name})"
                    for f in sorted((ROOT/"data/figures").glob("BASKET_*.png")))
    return {"README.md": readme, "docs/report.md": report, "docs/full_results.md": "\n".join(contents)+"\n"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    for name, doc in render().items():
        dest = ROOT / name
        if check:
            if not dest.exists() or dest.read_text(encoding="utf-8") != doc:
                raise SystemExit(f"{name} is out of date. Run python make_report.py")
        else:
            dest.write_text(doc, encoding="utf-8")
