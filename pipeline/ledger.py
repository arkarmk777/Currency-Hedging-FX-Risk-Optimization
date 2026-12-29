"""Self-financing USD ledger for an asset portfolio and a short FX overlay.

At a roll close the old forward settles into portfolio cash. After paying
the new spread, the remaining wealth is invested in the underlying and the
new forward starts at zero value. The number of foreign units then stays
fixed until settlement. Marks use changes in spot plus linearly accrued
forward points, an approximation that ignores collateral and discounting.
"""

import numpy as np
import pandas as pd


def _roll_schedule(cal, freq):
    """First observations per period and predetermined weekday accrual clocks."""
    if freq not in ("M", "Q"):
        raise ValueError("Expected monthly (M) or quarterly (Q) rolls")
    periods = cal.to_period(freq)
    roll = np.flatnonzero(~periods.duplicated())
    # Roll on the first observation in the next period. Use its scheduled
    # first weekday for points accrual, even if the sample ends earlier.
    day = cal.values.astype("datetime64[D]")
    maturity = (periods[roll] + 1).start_time.values.astype("datetime64[D]")
    maturity = np.busday_offset(maturity, 0, roll="forward")
    life = np.busday_count(day[roll], maturity)
    if (life < 1).any():
        raise ValueError("A forward must have at least one business day of tenor")

    # The previous close determines which contract earns today's marks.
    old = np.searchsorted(roll, np.maximum(np.arange(len(cal)) - 1, 0), side="right") - 1
    since = np.busday_count(day[roll[old]], day)
    elapsed = np.minimum(since, life[old]) / life[old]
    prior = np.roll(elapsed, 1)
    prior[0] = 0.0
    prior[roll[roll + 1 < len(cal)] + 1] = 0.0
    return roll, old, prior, elapsed - prior


def hedge_engine(ratios, E, s_usd, prem, spread, cal, freq="M", cost_mult=1.0, *, underlying):
    """Return net overlay increment, gross forward P&L, cost and carry.

    Inputs use decimal returns, exposures as fractions of NAV and spot in
    USD per foreign unit. Ratios may exceed one for proxy hedges. All four
    outputs use prior combined NAV as denominator. The hedged return is
    underlying + increment. The increment includes the effect of holding
    an unsettled forward mark rather than investing that amount in assets.
    The three currency-level outputs are gross P&L (including carry), paid
    spread (positive) and the carry component of gross P&L respectively.

    No new position earns a return until the first observation after a roll.
    For efficiency each period uses one USD of just-invested roll wealth as
    its numeraire. The normalization cancels when dividing by prior wealth.
    """
    cal = pd.DatetimeIndex(cal)
    if not len(cal) or cal.hasnans or not cal.is_monotonic_increasing or not cal.is_unique:
        raise ValueError("Calendar must be nonempty, sorted and unique")
    if not isinstance(underlying, pd.Series) or not underlying.index.equals(cal):
        raise ValueError("Underlying returns must be a Series aligned to the calendar")
    r = underlying.to_numpy(dtype=float)
    if not np.isfinite(r).all() or (r <= -1).any():
        raise ValueError("Underlying returns must be finite and greater than -100%")
    if not np.isfinite(cost_mult) or cost_mult < 0:
        raise ValueError("Cost multiplier must be finite and nonnegative")
    roll, old, prior, step = _roll_schedule(cal, freq)
    rd, cols = cal[roll], E.columns
    if not cols.is_unique or not len(cols):
        raise ValueError("Currency labels must be nonempty and unique")

    def panel(frame, dates, label):
        values = frame.loc[dates, cols].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Missing or non-finite {label}")
        return values

    spot = panel(s_usd, cal, "spot")
    weight = panel(E, rd, "exposure")
    ratio = panel(ratios, rd, "hedge ratio")
    points = panel(prem, rd, "forward premium")
    width = panel(spread, rd, "spread")
    if (spot <= 0).any() or (weight < 0).any() or (ratio < 0).any() or (width < 0).any():
        raise ValueError("Expected positive spot and nonnegative exposures, ratios and spreads")

    # Fixed foreign units and total forward points per USD of invested wealth.
    notionals = ratio * weight
    units = notionals / spot[roll]
    contract_carry = notionals * points
    prev_spot = np.vstack((spot[0], spot[:-1]))
    prev_mark = ((spot[roll[old]] - prev_spot) * units[old] + prior[:, None] * contract_carry[old]).sum(axis=1)
    carry = step[:, None] * contract_carry[old]
    delta = (prev_spot - spot) * units[old] + carry

    # The asset index tracks growth since the previous roll, excluding the
    # roll day's return (already in settled, reinvested capital at that close).
    asset_index = np.cumprod(1 + r)
    prev_assets = np.r_[asset_index[0], asset_index[:-1]] / asset_index[roll[old]]
    prev_nav = prev_assets + prev_mark
    before_fees = prev_nav + prev_assets * r + delta.sum(axis=1)
    if (prev_nav <= 0).any() or (before_fees <= 0).any() or not np.isfinite(before_fees).all():
        raise ValueError("Invalid combined NAV, check exposure size and price paths")

    # With spread c per dollar invested, post-fee NAV = pre-fee NAV/(1+c).
    # At the close this post-fee NAV funds both the assets and the new hedge.
    charges = notionals * width * cost_mult
    invested = before_fees[roll] / (1 + charges.sum(axis=1))
    cost = np.zeros_like(spot)
    cost[roll] = charges * (invested / prev_nav[roll])[:, None]
    gross = delta / prev_nav[:, None]
    increment = gross.sum(axis=1) - cost.sum(axis=1) - r * prev_mark / prev_nav

    return (
        pd.Series(increment, index=cal),
        pd.DataFrame(gross, index=cal, columns=cols),
        pd.DataFrame(cost, index=cal, columns=cols),
        pd.DataFrame(carry / prev_nav[:, None], index=cal, columns=cols),
    )
