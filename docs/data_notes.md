# Data and reconstruction notes

## Historical sample

The update uses licensed WRDS extracts from the supplied QF603.V1 archive and the portfolio specification in the revised research project. No live vendor query was made. The long sample contains 225 months of portfolio returns from January 2008 through September 2026. Eleven of the fourteen spot series end on October 20 while ETF records extend to October 27. September 30, 2026 is the last complete common month-end. The comparison of nine policies uses the final 105 months, from January 2018.

## Inputs for a local rebuild

Place these eight files under `data/wrds/`. Keep that directory private. Run `python run_all.py --check-inputs` to validate headers and the first data row, then `python run_all.py` to run the full analysis. Preflight does not certify data coverage, vendor corrections, or publication dates. The expected column names appear in [run_all.py](../run_all.py).

| Extract | Purpose |
| --- | --- |
| `ds_etf_dsf.csv` | Local and USD ETF total return indices |
| `ds_index_values.csv` | Index histories before selected funds launched |
| `ds_cmdy_values.csv` | Commodity series |
| `ds_fx_rates.csv` and `ds_fx_rates_basket.csv` | Datastream spot and outright forward records |
| `frb_fx_daily.csv` | Currency checks and broad dollar index |
| `brl_rates_monthly.csv` | Brazilian Selic target, ID 139489 |
| `us_rates_daily.csv` | Four-week US Treasury bill |

Optional acquisition scripts require a licensed account, `python -m pip install wrds` and the `WRDS_USERNAME` environment variable. [The connection helper](../pipeline/wrds_access.py) delegates authentication to the WRDS client. The [basket](../pipeline/fetch_basket_wrds.py) and [general](../pipeline/fetch_wrds.py) scripts are historical acquisition aids. The two interest-rate extracts for the BRL proxy must be supplied separately. Live acquisition has not been tested for this revision.

## Portfolio weights

`data/reference/` holds GIC's published asset mix and geography, typed in from its annual reports, and the tables derived from them.

- **Included assets** — developed and emerging equities, nominal bonds, inflation-linked bonds, cash, commodities. Private equity, real estate and absolute return are dropped and the rest rescaled to 100.
- **Timing** — each mix applies from the report's release date (`PUB_DATES` in `build_basket.py`). The 2008 mix is used from January 2008, before its release on 23 September 2008.
- **After March 2024** — GIC's "Equities" group includes private equity, so a public-market split cannot be recovered. The 2024 asset mix is carried forward. The equity country split does update for 2025 and 2026. GIC's Americas, EMEA and Asia Pacific totals are divided using the 2024 shares within each region, and applied from 31 July of each year.
- **Cash and commodities** — published for 2008–2012. From 2013 we assume 5 and 3 points of the GIC portfolio.
- **Equity countries** — GIC's country figures are used where they exist. Where only a region is given, it is split using the last published shares within that region (`gic_country_split.py`). The published geography covers the entire portfolio. Applying it to equities is an approximation.

## Cells

| Cell | Holdings | Before the ETF's launch |
|:--|:--|:--|
| US equities | VTI | |
| UK equities | ISF | |
| Eurozone equities | CEU | EXW1 to January 2010 |
| Other Europe | 70% CSSMI (CHF), 30% XACT OMXS30 (SEK) | |
| Japan | 1306 | |
| Australia | STW | |
| China and Hong Kong | 2800, with 30% CSOP A50 (2822) from 2013 | |
| Korea | 069500 | |
| Taiwan | 0050 | |
| Other Asia | 75% NIFTYBEES (INR), 25% ES3 (SGD) | Nifty index to November 2009 |
| Latin America | 80% BOVA11 (BRL), 20% NAFTRAC (MXN) | Bovespa index to December 2008 |
| USD bonds | AGG | |
| EUR bonds | IEAG | DBXN to March 2009 |
| JPY bonds | 2510 | JGB future to December 2017, without a cash return (about 0.1% a year too low) |
| GBP bonds | IGLT | |
| Inflation-linked | TIP (USD), INXG (GBP), IBCI (EUR): three cells | |
| Cash | BIL | |
| Commodities | DBC | |

## Market data and trade timing

The portfolio uses the union of weekday observations. Local holidays can leave a prior close in the panel. The model assumes roll-day prices and observed weights are available at the same close. It omits execution delays, asynchronous market closes, settlement calendars and intraday funding. This can make daily estimates less representative than monthly measures.

- The first observed weekday of each month is the roll date. Settle the old forward before sizing the next one. At the sample end, only accrued points and spot movements through that date enter wealth. The ledger uses a scheduled weekday clock and a linear accrual approximation.
- Spot instruments use a fixed units-per-USD mapping. H.10 is a diagnostic. AUD, EUR and GBP forwards are inverted. The overlay rejects missing spot prices more than seven calendar days old.
- Reject one-month premiums with absolute magnitude of 3% or more. A valid premium can be carried for seven calendar days, followed by an assumed zero. The three-month sensitivity uses an 8% threshold. It uses the monthly spread estimate at each quarterly roll.
- Each valid spread comes from a same-date positive mid, positive bid and higher offer. The model charges the full relative spread, carries it for at most seven days, caps it at 30 bp and assumes 10 bp when unavailable. An uncapped case tests the effect of wide KRW quotes.
- No BRL outright was available. Daily CDI has conflicting entries on 753 dates. Use the monthly Selic target from the start of the following month for up to 93 days and the US four-week bill after one calendar day for up to seven days. These lags are assumptions because the extracts lack release timestamps. The monthly premium is `((1 + US rate) / (1 + BR rate)) ** (1/12) - 1`. Charge an assumed 15 bp spread and use zero carry if a required rate expires.
- The TWD instrument is labelled one week, but the vendor tenor code and curve position suggest one month. The reconstruction uses the quote unscaled and compares a three-month proxy. Onshore CNY may understate offshore execution costs. HKD’s peg can make individual regression coefficients unstable.
- The reconstruction excludes the anomalous XACT OMXS30 observation on May 5, 2015. The original study identified a large move that reversed immediately.

## Reading the output

The primary comparison is [policy_comparison.csv](../data/results/policy_comparison.csv). The common start removes any inherited forward position from the training period. Historical rolling proxy comparisons, full-sample fitted sizes and timing rule variants are secondary diagnostics. The selected trio minimizes training tracking error before carry and spreads. Its test returns include both.

Annualized volatility uses the observed number of daily observations per year or twelve monthly observations. The trend rule uses 252 weekdays. The main paired bootstrap resamples complete months in blocks averaging six months. The four-rule reality check uses 5,000 draws. Separate long-sample and paired policy intervals use 10,000 draws. Independent bootstrap runs in the supporting G3 tables can differ slightly in percentile endpoints.

Raw inputs, individual daily series and monthly pricing panels are excluded. The [release manifest](../public_tables.txt) lists the derived CSVs used in the distribution. Only rebuild the analysis in a private workspace with appropriate data access.
