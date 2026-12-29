# How much currency protection can three forwards buy?

*Foo Weng Khee and Kaung, SMU MQF*

This study models a USD portfolio using GIC’s published public-market allocation as a starting point. The positions and results are a research reconstruction. GIC’s actual holdings, trades and performance are unknown.

From January 2018 through September 2026, a full hedge of 14 foreign currencies lowered annualized volatility from **9.20% to 7.28%**. A hedge using only **EUR, JPY, SGD** reached **7.43%**. It retained 92.4% of the reduction while saving 11.1 basis points a year in modeled spreads.

![Annualized volatility and modeled annual spread cost for nine policies](data/figures/BASKET_policy_cost.png)

The three currencies were selected from 364 combinations using data through December 2017. The separate G3 comparison uses EUR, JPY and GBP, a group chosen after inspecting the sample. All nine policies start with no open contracts and pay modeled spreads from their first roll.

**The main finding is lower risk.** The 90% interval for the full hedge’s annual compound return advantage spans -0.49 to +2.35 percentage points. The 99% GARCH risk model also underestimated extreme losses across the comparison.

[Research note](docs/report.md) · [Results and figures](docs/full_results.md) · [Data and assumptions](docs/data_notes.md) · [Revision history](docs/changes.md)

## Reproduce the published tables

Use Python 3.11 or 3.12 in a fresh environment. These checks work with the aggregate tables in this distribution.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python make_report.py --check
```

Run `python make_report.py` to regenerate the Markdown. For a fresh historical run, supply the eight licensed extracts listed in the data notes, then run `python run_all.py --check-inputs` and `python run_all.py`. This distribution excludes vendor extracts and daily paths. The offline tests cover synthetic trades, quote availability, training cutoffs and agreement among the published results.
