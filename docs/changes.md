# Historical rebuild through September 2026

This revision combines the revised project’s portfolio specification with the supplied historical extracts. The previous October endpoint included an incomplete month. Use the [research note](report.md) and [results index](full_results.md) for current estimates.

## Accounting and estimation

- A shared [USD ledger](../pipeline/ledger.py) settles the outgoing contract, charges the spread and sizes the next contract using post-cost wealth. Foreign units stay fixed between rolls. Daily returns include open marks in the wealth denominator.
- The return bridge identifies spot, carry, trading cost, the balance adjustment and within-month compounding. It reconciles to the arithmetic difference of compounded monthly returns.
- The constrained hedge uses training-period exposure bounds and scaling. Every test-period overlay starts with zero open forwards. The static 50% benchmark resets every month throughout.
- Instruments have fixed quotation directions, forward pricing uses bounded availability windows, and lagged rates replace the ambiguous daily CDI series for BRL.

## Evidence and reproducibility

- The common 2018 comparison adds a training-only search across 364 possible currency trios. Fixed, annual, rolling and capped G3 remain separate retrospective comparisons.
- The risk evaluation includes paired intervals, drawdowns, realized tail losses, a proxy for liquidity needs, divergence shocks and one-day forecast tests for all nine policies.
- The preflight checks eight local extracts. Offline tests check quote timing, ledger arithmetic against an independent implementation, partial periods, future-data invariance, cost scaling, model selection and agreement between tables.
- The release includes the research code, assumptions, approved derived tables and charts. Licensed extracts and daily market paths remain private.
