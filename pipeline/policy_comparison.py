"""Nine FX overlays on the same 2018-onward USD portfolio.

All overlays start flat. The first test-day close opens the first contract and
pays its spread. Historical fits use monthly observations through the prior
month. The fixed and selected policies freeze portfolio fractions, not dollar
amounts. All contracts roll monthly regardless of fitting frequency.

The G3 comparison is retrospective. The selected trio is a separate check:
minimize centered FX tracking error over all 364 triples using training data
alone. Selection does not consider carry, spreads or post-2017 performance.
"""
from itertools import combinations

import matplotlib
import numpy as np
import pandas as pd
from scipy.optimize import nnls

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import build_basket as bb
import dynamic_hedge as dh
from ledger import hedge_engine
from optimal_hedge import EST_END, OOS_START, WINDOW, monthly, proxy_notionals

G3 = ["EUR", "JPY", "GBP"]
OUT = bb.ROOT / "data" / "results"


def choose_three(currency, fx, cutoff):
    """Nonnegative regression with an intercept via centering, using a common sample."""
    sample = pd.concat([currency.rename("basket"), fx], axis=1).loc[:cutoff]
    if len(sample) < 24 or not np.isfinite(sample.to_numpy()).all() or fx.shape[1] < 3:
        raise ValueError("Need at least 24 complete training months and three currencies")
    z = sample - sample.mean()
    best_error = np.inf
    for subset in combinations(sorted(fx.columns), 3):
        weights, error = nnls(z[list(subset)].to_numpy(), z["basket"].to_numpy())
        if error < best_error:
            winner = pd.Series(weights, index=subset)
            best_error = error
    return winner


def policy_ratios(exposure, currency, fx):
    """Return monthly target ratios. Inputs are roll-date weights and month-end returns."""
    if (exposure.index <= pd.Timestamp(EST_END)).any():
        raise ValueError("Every roll date must follow the training cut-off")
    selected = choose_three(currency, fx, EST_END)
    fixed = proxy_notionals(currency, fx, G3, EST_END)
    first = exposure.index

    def fitted(cols, annual=False):
        rows, by_year = [], {}
        for d in first:
            if annual:
                if d.year not in by_year:
                    cutoff = pd.Timestamp(d.year - 1, 12, 31)
                    by_year[d.year] = proxy_notionals(currency, fx, cols, cutoff)
                weights = by_year[d.year]
            else:
                cutoff = dh.prev_month_end(d)
                weights = proxy_notionals(currency.loc[:cutoff].tail(WINDOW), fx, cols, cutoff)
            rows.append(weights)
        return pd.DataFrame(rows, index=first)

    def ratios(notional):
        if isinstance(notional, pd.Series):
            notional = pd.DataFrame([notional] * len(first), index=first)
        if not np.isfinite(notional.to_numpy()).all():
            raise ValueError("Missing fitted notionals")
        # A ratio cannot implement a fixed notional on a zero-weight leg.
        target = notional.reindex(columns=exposure.columns, fill_value=0)
        if ((target > 0) & (exposure <= 0)).any().any():
            raise ValueError("A proxy leg has zero underlying exposure")
        return target.div(exposure.where(exposure > 0)).fillna(0)

    annual = ratios(fitted(G3, annual=True))
    return {
        "Unhedged": exposure * 0,
        "Static 50%": exposure * 0 + 0.5,
        "Full hedge": exposure * 0 + 1,
        "EUR rolling": ratios(fitted(["EUR"])),
        "G3 fixed": ratios(fixed),
        "G3 rolling": ratios(fitted(G3)),
        "G3 annual": annual,
        "G3 capped": annual.clip(upper=1.0),
        "Selected three": ratios(selected),
    }


def peak_mark_loss(returns, gross):
    """Largest netted negative forward mark as percent of entry NAV.

    Daily forward P&L is scaled by prior combined wealth. Reconstruct dollar
    marks before summing. A roll-day move belongs to the *outgoing* contract.
    This stylised variation-margin proxy excludes initial margin, haircuts,
    thresholds, intraday calls, financing and settlement lags.
    """
    nav = (1 + returns).cumprod()
    prior = nav.shift(1, fill_value=1.0)
    cycle = returns.index.to_period("M")
    entry_nav = nav.groupby(cycle).transform("first").shift(1)
    old_cycle = pd.Series(cycle, index=returns.index).shift(1)
    marks = (gross.sum(axis=1) * prior).groupby(old_cycle).cumsum()
    return 100 * max(0.0, -(marks / entry_nav).min())


def evaluate(underlying, cash, exposure, spot_usd, premium, spreads, currency):
    """Produce paired returns and summary statistics on identical dates."""
    dates = underlying.loc[OOS_START:].index
    first = dates[~dates.to_period("M").duplicated()]
    own = exposure.loc[first]
    fx = monthly(spot_usd.pct_change(fill_method=None).fillna(0.0))
    policies = policy_ratios(own, monthly(currency), fx)
    years = bb.years_of(dates)
    sample = underlying.loc[dates]
    rows, paths = {}, {}
    for name, ratios in policies.items():
        inc, gross, fees, carry = hedge_engine(
            ratios, exposure.loc[dates], spot_usd.loc[dates], premium.loc[dates],
            spreads.loc[dates], dates, underlying=sample
        )
        ret = sample + inc
        if not np.isfinite(ret.to_numpy()).all() or not ret.index.equals(dates):
            raise ValueError(f"Invalid daily returns for {name}")
        paths[name] = ret
        m = bb.metrics(ret, cash)
        notionals = own * ratios
        # Immediate translation and short-forwards impact. Only G3 rises by 5%.
        # Other currencies, local prices, interest rates and trading costs are held fixed.
        residual = own[G3] - notionals[G3]
        legs = notionals.columns[(notionals > 1e-9).any()]
        rows[name] = {
            "start": dates[0].date(), "end": dates[-1].date(), "n_rolls": len(first),
            "currencies": " ".join(legs) or "None",
            "cagr_pct": m.cagr_pct, "ann_vol_pct": m.ann_vol_pct, "monthly_vol_ann_pct": m.monthly_vol_ann_pct,
            "max_drawdown_pct": m.max_drawdown_pct, "worst_day_pct": m.worst_day_pct,
            "es99_daily_pct": 100 * ret[ret <= ret.quantile(0.01)].mean(),
            "cost_pct_pa": 100 * fees.sum().sum() / years, "carry_pct_pa": 100 * carry.sum().sum() / years,
            "peak_notional_pct": 100 * notionals.sum(axis=1).max(),
            "peak_single_pct": 100 * notionals.max().max(),
            "peak_mtm_loss_pct": peak_mark_loss(ret, gross),
            "g3_up5_worst_pct": 5 * residual.sum(axis=1).min(),
            "eur_up10_worst_pct": 10 * residual["EUR"].min(),
        }
    table = pd.DataFrame.from_dict(rows, orient="index").rename_axis("policy")
    risk = table["monthly_vol_ann_pct"]
    gap = risk["Unhedged"] - risk["Full hedge"]
    table["share_of_full_monthly_vol_cut_pct"] = 100 * (risk["Unhedged"] - risk) / gap if gap > 0 else np.nan
    return table, pd.DataFrame(paths).rename_axis("marketdate")


def plot(table, destination):
    """Aligned panels use the same row order so close or identical results stay visible."""
    navy, muted, guide = "#142D45", "#4F6577", "#E3EBF0"
    policies = table.sort_values("monthly_vol_ann_pct", ascending=False, kind="stable")
    risk = policies["monthly_vol_ann_pct"]
    fees = policies["cost_pct_pa"] * 100
    colors = ["#0A796E" if n.startswith("G3") else "#305DAC" for n in policies.index]
    fig = plt.figure(figsize=(11.4, 6.0), facecolor="white")
    fig.text(.035, .91, "Currency hedges at a common starting date", fontsize=20, weight="bold", color=navy)
    fig.text(.035, .848, f"{pd.Timestamp(table.start.iloc[0]):%b %Y} – {pd.Timestamp(table.end.iloc[0]):%b %Y}"
             "    /    USD portfolio    /    Monthly forward rolls", fontsize=11, color=muted)
    left = fig.add_axes([.213, .165, .337, .586])
    right = fig.add_axes([.612, .165, .35, .586])
    fig.text(.035, .771, "Policy", color=navy, weight="bold", fontsize=11)
    y = np.arange(len(risk))
    lo = np.floor(risk.min() * 2) / 2 - 0.25
    hi = risk.max() + max(.64, .25 * (risk.max() - lo))
    for ax, title in ((left, "Annualized volatility (%)"), (right, "Annual spread cost (bp)")):
        ax.set_title(title, fontsize=11, weight="bold", color=navy, pad=9, loc="left")
        ax.spines[:].set_visible(False)
        ax.set_ylim(-.55, len(y) - .45)
        ax.set_yticks([])
        ax.tick_params(axis="x", colors=muted, labelsize=9, length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=guide, lw=.75)
        ax.axhline(-.53, color=guide)
    left.set_xlim(lo, hi)
    right.set_xlim(0, fees.max() * 1.25)
    left.hlines(y, lo, hi, color=guide, lw=.7)
    left.scatter(risk, y, color=colors, s=64, edgecolors="white", zorder=3)
    right.barh(y, fees, height=.38, color=colors)
    for i, name in enumerate(policies.index):
        fig.text(.035, .165 + .586 * (i + .55) / (len(y) + .1), name, va="center",
                 fontsize=10.5, color=colors[i], weight="bold")
        for ax, value, places in ((left, risk.loc[name], 2), (right, fees.loc[name], 1)):
            ax.annotate(f"{value:.{places}f}", (value, i), (8, 0), textcoords="offset points", va="center",
                        fontsize=10, color=navy, bbox=dict(facecolor="white", pad=.3, edgecolor="none"))
    fig.text(.035, .048, "Volatility uses monthly net returns. G3 covers EUR, JPY and GBP. Costs exclude funding and collateral.",
             fontsize=10, color=muted)
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def main():
    exposures, daily, attr, _, spot, premium, spreads, currencies = dh.build_inputs()
    table, paths = evaluate(
        daily["replica"], daily["CASH"], exposures[currencies], 1 / spot[currencies],
        premium, spreads, attr["currency"]
    )
    table.to_csv(OUT / "policy_comparison.csv", float_format="%.6f")
    paths.to_csv(OUT / "policy_daily.csv", float_format="%.12g")
    plot(table, bb.FIG / "BASKET_policy_cost.png")
    print(table[["cagr_pct", "monthly_vol_ann_pct", "cost_pct_pa", "es99_daily_pct"]].round(3))


if __name__ == "__main__":
    main()
