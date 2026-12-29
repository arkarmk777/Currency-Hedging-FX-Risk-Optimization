# Currency hedging for a GIC-style USD portfolio

*Foo Weng Khee and Kaung, SMU MQF*

## What three contracts bought

From January 2018 through September 2026, a full hedge of 14 foreign currencies lowered annualized volatility from **9.20% to 7.28%**. A hedge using only **EUR, JPY, SGD** reached **7.43%**. It retained 92.4% of the reduction while saving 11.1 basis points a year in modeled spreads.

The three-currency hedge gave up 0.15 percentage points of volatility protection. Its worst drawdown was -16.73%, compared with -16.03% for the full hedge. The choice depends on the value of wider coverage versus the cost and operational work of maintaining 11 more forwards.

![Annualized volatility and modeled annual spread cost for nine policies](../data/figures/BASKET_policy_cost.png)

## Nine policies over the same 105 months

| Policy | CAGR | Volatility | Max drawdown | Cost (bp/yr) | Risk reduction retained |
|:--|--:|--:|--:|--:|--:|
| Unhedged | 4.86% | 9.20% | -22.24% | 0.0 | 0.0% |
| Static 50% | 5.35% | 8.18% | -18.69% | 18.6 | 53.3% |
| Full hedge | 5.82% | 7.28% | -16.03% | 37.2 | 100.0% |
| EUR rolling | 5.66% | 7.79% | -17.44% | 13.9 | 73.4% |
| G3 fixed | 6.23% | 7.37% | -16.56% | 18.1 | 95.3% |
| G3 rolling | 6.03% | 7.57% | -16.78% | 16.3 | 84.9% |
| G3 annual | 6.19% | 7.40% | -16.59% | 17.7 | 93.7% |
| G3 capped | 5.77% | 7.99% | -17.13% | 11.5 | 63.4% |
| Selected three | 5.75% | 7.43% | -16.73% | 26.1 | 92.4% |

Volatility is the standard deviation of monthly net returns multiplied by √12. CAGR uses elapsed calendar time. Drawdowns use daily portfolio wealth. Costs are sums of paid spread contributions per year. Risk reduction retained divides each volatility decline from unhedged by the decline from full coverage. It measures historical risk reduction. Each strategy’s hedge notional is reported separately.

- **Full and 50%** reset each currency against its own exposure monthly. Every policy starts flat and opens at the first observed close. Currency selection and fitted weights use completed months only.
- **Selected three** minimizes the centered training error in monthly portfolio FX returns over all 364 trios. Nonnegative least squares sets the portfolio fractions, frozen after 2008–2017. This comparison measures performance after the fitting window. The study design itself is retrospective.
- **G3** uses EUR, JPY and GBP. The group was chosen with hindsight. Its fixed weights were fitted through 2017. Rolling regressions use the previous 36 months. Annual fits use an expanding history through the prior December. Capped applies the annual fit but limits each position to its direct exposure every month. EUR rolling uses the same 36-month window with a single predictor.

Fixed G3 retained 95.3% at 18.1 bp per year. The exposure cap on the annual rule reduced retention from 93.7% to 63.4%. A proxy can sell more of one currency than the portfolio owns, creating exposure to relative currency moves.

## How much confidence to place in the result

For full coverage versus unhedged, the monthly volatility ratio was 0.791 with a 90% interval of 0.753 to 0.832. The compound return difference was +0.97 percentage points per year with a 90% interval of **-0.49 to +2.35**. The data support a volatility reduction more clearly than a return advantage.

Against full coverage, the selected trio’s volatility ratio was 1.020 (1.008 to 1.029). Its annual compound return difference was -0.08 points (-0.40 to +0.24). These paired stationary bootstrap intervals use 10,000 draws with six-month average blocks. Each draw resamples both policies together, conditional on the fitted rules. It does not repeat model selection or adjust for every comparison. Bootstrap CAGR annualizes complete monthly observations, which can differ slightly from elapsed-time CAGR.

[Paired intervals and separate arithmetic-mean tests](../data/results/policy_inference.csv) · [All policy metrics](../data/results/policy_comparison.csv)

## How the hedges can fail

| Policy | Worst 1% mean | Peak mark loss | G3 +5% impact¹ | VaR breaches | Joint p |
|:--|--:|--:|--:|--:|--:|
| Unhedged | -1.87% | 0.00% | 1.31% | 21 | 0.0149 |
| Static 50% | -1.74% | 1.45% | 0.65% | 21 | 0.0149 |
| Full hedge | -1.63% | 2.89% | 0.00% | 22 | 0.0013 |
| EUR rolling | -1.73% | 2.72% | -0.80% | 23 | 0.0009 |
| G3 fixed | -1.71% | 3.26% | -0.98% | 23 | 0.0009 |
| G3 rolling | -1.72% | 2.95% | -0.74% | 22 | 0.0013 |
| G3 annual | -1.71% | 3.20% | -0.87% | 23 | 0.0009 |
| G3 capped | -1.76% | 2.06% | 0.00% | 22 | 0.0013 |
| Selected three | -1.68% | 2.91% | -0.02% | 20 | 0.0020 |

¹ The shock raises EUR, JPY and GBP by 5% against USD simultaneously, holding other currencies and local prices flat. The table shows the smallest net impact across actual roll dates. The fixed G3 loss can reach 0.98% even though those currencies appreciate. A full hedge offsets the immediate translation move at inception.

The worst 1% mean is the average daily return at or below each policy’s empirical first percentile. Peak mark loss measures the largest negative net mark on an open forward book relative to wealth at entry. It approximates potential liquidity needs under netting. Actual collateral depends on thresholds, haircuts, settlement, funding and intraday prices.

The one-day 99% Student-t GARCH model used an initial 1,000 observations and refitted every 63 observations. From 2021-11-01 through 2026-09-30, it expected 12.83 breaches over 1,283 observations per policy and observed 20–23. For 9 of 9 policies, the forecasts failed the joint test of coverage and independence at the 5% level. The model understated the frequency of extreme losses in this window. The portfolios share the same assets, so the tests are correlated.

[Coverage tests including historical simulation and normal forecasts](../data/results/policy_var.csv)

## What the longer sample adds

The longer reconstruction starts in January 2008. The first allocation was published in September 2008, so the early history uses later information. **Starting in 2009** removes this specific issue. Annualized daily volatility then fell from 8.17% to 6.75%. These daily estimates use a different frequency from the main table.

Including the financial crisis, annualized monthly volatility fell from 10.43% to 8.13%. Weekly local and FX components had correlation 0.40, so they tended to amplify one another. The full hedge raised observed CAGR from 4.48% to 5.06%, with a 90% bootstrap interval for the difference of -0.68 to +1.79 points. Opposite dollar moves illustrate why realized gains depend on the period.

| Period | Unhedged | Full hedge |
|:--|--:|--:|
| 2017-01-01 to 2017-12-31 | 17.24% | 12.21% |
| 2022-01-01 to 2022-10-31 | -19.04% | -13.11% |

The full-history test compared carry, trend, minimum variance and a carry–trend blend with an exact 50% monthly reset. The best mean excess return came from carry at +0.30 points per year. A centered bootstrap across all four rules gave p = 0.269. This is weak evidence for timing skill.

[Construction checks](../data/results/robust_C_construction.csv) · [Historical episodes](../data/results/scn_historical_episodes.csv) · [Timing rules](../data/results/dynamic_inference.csv) · [Long-sample intervals](../data/results/hedge_bootstrap.csv)

## Do forward premiums forecast exchange rates?

Across 3,136 currency-months, the regression of subsequent currency changes on premiums gave a slope of 0.35. With standard errors clustered by month, the data were compatible with both zero (p = 0.516) and one (p = 0.236). Carry alone beat a no-change forecast in 1 of 14 currencies. Its mean root-mean-square error ratio was 1.015, where a ratio below one would favor carry.

One result merits a closer look. The carry setting chosen by training Sharpe earned +0.58 points per year above the 50% benchmark in the test window (unadjusted arithmetic-mean p = 0.014). This is a single comparison among several rules. An aggregate test of carry predicting the dollar also varied with the lag choice, with 3 lags (p = 0.521), 6 lags (p = 0.022), 9 lags (p = 0.123). The signal evidence depends on the test specification.

[Currency regressions](../data/results/xc_fama_exclusions.csv) · [Forecast errors](../data/results/it_oos_summary.csv) · [Training selections](../data/results/hr_train_test.csv) · [Lag sensitivity](../data/results/xc_toda_yamamoto.csv)

## Portfolio accounting and costs

At each monthly roll the outgoing hedge settles at the close. The portfolio pays the modeled spread and sets new foreign units from post-cost wealth. Units stay fixed between rolls. Daily returns divide asset gains and forward mark changes less fees by prior combined wealth. Forward points accrue on scheduled weekdays. This approximates interim fair value and omits discounting, collateral interest, funding costs and market impact.

Across the long sample, the arithmetic difference of monthly returns annualizes to +0.339 points. The components, in percentage points per year, are spot offset (+0.728), carry (+0.023), spread (-0.377), the effect of open marks on invested wealth (+0.056) and within-month compounding (-0.091). Rounding can affect the sum. This calculation is separate from the compound growth difference.

The full-spread model caps most quotes at 30 bp. KRW exceeded the cap on 102 of 225 rolls. Removing the cap raised the full hedge’s long-sample cost from 37.8 to 40.7 bp per year. Doubling baseline spreads left a CAGR difference of +0.18 points.

[Return reconciliation](../data/results/xc_bridge.csv) · [Spread sensitivity](../data/results/xc_spread.csv) · [Portfolio and data assumptions](data_notes.md) · [All results](full_results.md)

The allocation is a stylized public-market reconstruction, with assumed splits, ETF substitutions and a synthetic BRL forward. These results cannot establish GIC’s realized performance or its actual hedging policy.
