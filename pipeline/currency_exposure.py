"""
currency_exposure.py -- the replica's exposure to each currency, daily and by year, from the realised cell weights.

    python pipeline/currency_exposure.py      (after build_basket.py; decompose_basket.py supplies the part currencies)

Exposure to currency c on a day = sum over holdings in c of (cell weight x within-cell share), with the within-cell
shares and splice windows from build_basket.CELLS and the fund base currencies from decompose_basket.PART_CUR
(IBCI and IEAG count as EUR although their Datastream lines are London listings).
Outputs: data/results/basket_currency_exposure_daily.csv, _yearly_avg.csv, _yearend.csv; a section inserted into
docs/full_results.md before the hedging section.
"""
import sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import build_basket as bb                                   # noqa: E402
import decompose_basket as dc                                # noqa: E402


def exposure_daily():
    W = pd.read_csv(ROOT / "data" / "results" / "basket_weights_daily.csv", index_col=0, parse_dates=True)
    cal = W.index
    cols = {}
    for name, parts in bb.CELLS.items():
        for src, key, share, d0, d1 in parts:
            lo = pd.Timestamp(d0) if d0 else cal[0]
            hi = pd.Timestamp(d1) if d1 else cal[-1]
            act = (cal >= lo) & (cal <= hi)
            cur = dc.PART_CUR[key]
            cols.setdefault(cur, pd.Series(0.0, index=cal))
            cols[cur] = cols[cur] + (W[name] * share).where(act, 0.0)
    E = pd.DataFrame(cols) * 100
    return E[sorted(E.columns, key=lambda c: -E[c].mean())]


def main():
    E = exposure_daily()
    avg = E.groupby(E.index.year).mean().round(2)
    avg["non_USD"] = 100 - avg["USD"]
    ye = E.groupby(E.index.year).last().round(2)
    E.to_csv(ROOT / "data" / "results" / "basket_currency_exposure_daily.csv", float_format="%.4f", date_format="%Y-%m-%d")
    avg.to_csv(ROOT / "data" / "results" / "basket_currency_exposure_yearly_avg.csv")
    ye.to_csv(ROOT / "data" / "results" / "basket_currency_exposure_yearend.csv")
    md = ["", "## Currency exposure of the replica by year (average daily weight, % of portfolio)", "", avg.to_markdown(), "",
          "Year-end weights: data/results/basket_currency_exposure_yearend.csv; daily: basket_currency_exposure_daily.csv. USD includes US equities, "
          "USD bonds, TIPS, cash and commodities; HKD is counted as its own currency although pegged. Bond currency shares are fixed at "
          "USD 55 / EUR 25 / JPY 15 / GBP 5, so EUR, JPY and GBP bond exposure moves only with the sleeve weight.", ""]
    p = ROOT / "docs" / "full_results.md"
    txt = p.read_text(encoding="utf-8")
    cut = txt.find("\n## Currency exposure of the replica")
    if cut > 0:                                              # replace an existing section (up to the next heading)
        nxt = txt.find("\n## ", cut + 5)
        txt = txt[:cut] + (txt[nxt:] if nxt > 0 else "")
    anchor = txt.find("\n## Currency hedging")
    block = "\n".join(md)
    txt = (txt[:anchor] + block + txt[anchor:]) if anchor > 0 else txt + block
    p.write_text(txt, encoding="utf-8")
    pd.set_option("display.width", 220)
    print(avg.to_string())
    return avg


if __name__ == "__main__":
    main()
