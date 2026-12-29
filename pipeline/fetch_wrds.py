"""
fetch_wrds.py -- pull every WRDS dataset the QF603 project can use, in batches, with resume.

From the project root with the optional wrds package installed and WRDS_USERNAME set:

    python pipeline/fetch_wrds.py                       everything
    python pipeline/fetch_wrds.py --only frb,vix        just some jobs (names listed below)
    python pipeline/fetch_wrds.py --rows 10000          smaller pieces, more frequent progress lines
    python pipeline/fetch_wrds.py --restart             throw away saved batches and start again

How batching works
  Every job is split into batches (usually one calendar year, or one table, or 200 series).
  Each batch streams from WRDS in pieces of --rows rows. Every piece is appended to a
  temporary file and a progress line is printed. When the batch finishes, the file is renamed
  to data/wrds/_parts/<job>/<batch>.csv, so it is saved for good.
  If the run stops (network, Duo time-out, Ctrl+C), run the same command again: finished
  batches are skipped and only missing ones are pulled. The current year's batch is always
  re-pulled, so a rerun also refreshes the latest data.
  When a job's batches are all in, they are combined into data/wrds/<job>.csv.

Jobs and why the project wants them
  frb       Federal Reserve H.10 FX spot (incl. USD/SGD) and H.15 US rates, daily and monthly.
            Cross-check for the MAS USD/SGD fix and the US leg of the carry.
  ff        Fama-French 3 and 5 factors plus momentum, daily and monthly. Market factor for
            Jensen's alpha and a risk-off control.
  vix       CBOE VIX daily. Candidate risk-off indicator for the hedge ratio (Part C).
  crsp      CRSP daily prices and total returns for VTI, VEA, VWO, BND, BNDX, DBC and the
            currency ETFs. Cross-check for the Yahoo adjusted closes (Part A).
  optionm   OptionMetrics standardised 30/91/182-day options on currency ETFs: UUP (dollar
            index), FXE, FXY, FXB, FXA, FXF. Gives implied volatility of the dollar and of
            EUR, JPY, GBP, AUD, CHF: the "implied volatility" indicator the plan lacked.
  macrofin  macrofin.fxdata. Small currency dataset; kept as a candidate carry factor.
  dsfx      Datastream currency-rate tables (ds2fxcode, ds2fxrate) for USD, SGD and the
            hedged currencies. Your account has no Datastream FX module, so this checks
            whether forward rate types exist here; the rate-type summary says so.
  dssearch  Searches Datastream economics and futures metadata for SGD rates, forwards and
            CME FX futures, saves every match, and pulls the values where the link from
            series to data table is unambiguous. EXPLORATORY: schemas are not documented
            here, so check data/wrds/_schema/ and the log if a table shows "manual mapping".

Output
  data/wrds/<job>.csv          combined data per job
  data/wrds/_parts/<job>/      saved batches (safe to delete once the combined files exist)
  data/wrds/_schema/           column lists of every WRDS table touched
  data/wrds/_log.txt           every progress line, appended across runs
  data/wrds/_summary.txt       files, rows and failed batches from the last run

Read-only: SELECT queries only. Your WRDS login is read from the saved password file.
WRDS data is licensed to you: do not commit data/wrds/ to a public repository.
"""
import argparse
import re
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE.parent / "data" / "wrds"
PARTS = OUT / "_parts"
SCHEMA = OUT / "_schema"
LOG = OUT / "_log.txt"

START = "2006-01-01"                       # swap-point history starts 2006; FX regressions use it
FIRST_YEAR = int(START[:4])
THIS_YEAR = pd.Timestamp.today().year
YEARS = [str(y) for y in range(FIRST_YEAR, THIS_YEAR + 1)]
QUERY_TIMEOUT_MS = 15 * 60 * 1000          # 15 minutes per query

PROJECT_ETFS = ["VTI", "VEA", "VWO", "BND", "BNDX", "DBC"]
FX_ETFS = ["UUP", "FXE", "FXY", "FXB", "FXA", "FXF"]
OPTION_DAYS = (30, 91, 182)
CURRENCIES = {"USD", "SGD", "EUR", "JPY", "GBP", "AUD", "CHF", "CNY", "CNH", "CAD",
              "TWD", "KRW", "INR", "HKD", "MYR", "THB", "IDR", "PHP"}
# Case-insensitive PostgreSQL regular expressions (no % signs, which raw_sql can misread).
ECON_TERMS = [r"singapore.*interbank", r"singapore.*interest", r"singapore.*rate",
              r"singapore.*exchange", r"singapore.*forward", r"singapore.*effective",
              r"\msora\M", r"sibor", r"swap offer", r"sg ?\$", r"s\$",
              r"1 ?m(onth)? (forward|fwd)", r"one month forward", r"3 ?m(onth)? (forward|fwd)"]
FUT_TERMS = [r"euro fx", r"japanese yen", r"british pound", r"australian dollar", r"swiss franc",
             r"singapore", r"dollar index", r"\msgd\M", r"usd ?/", r"\mcnh\M"]
MAX_SERIES = 400                            # cap on series pulled per Datastream search
KEYS_PER_BATCH = 200

T0 = time.time()
FAILED = []


# ----------------------------------------------------------------- logging
def hms(sec):
    sec = int(sec)
    return f"{sec // 3600:d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} [{hms(time.time() - T0)}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def short(e, n=200):
    return " ".join(str(e).split())[:n]


def sql_list(values):
    return ", ".join("'" + str(v).replace("'", "''") + "'" for v in values)


# ----------------------------------------------------------------- WRDS wrapper
class W:
    """Thin wrapper: caches table lists and column lists, keeps the query timeout set."""

    def __init__(self, db):
        self.db = db
        self._tables, self._cols = {}, {}
        self.timeout()

    def timeout(self):
        try:
            self.db.connection.exec_driver_sql(f"SET statement_timeout = {QUERY_TIMEOUT_MS}")
        except Exception:
            pass

    def rollback(self):
        try:
            self.db.connection.rollback()
        except Exception:
            pass
        self.timeout()                       # a rollback also undoes SET

    def tables(self, lib):
        if lib not in self._tables:
            try:
                self._tables[lib] = [t.lower() for t in self.db.list_tables(library=lib)]
            except Exception as e:
                self.rollback()
                log(f"  cannot list tables in {lib}: {short(e)}")
                self._tables[lib] = []
        return self._tables[lib]

    def has(self, lib, table):
        return table.lower() in self.tables(lib)

    def cols(self, lib, table):
        """DataFrame with columns 'name' and 'type' (lower-case), saved to _schema/."""
        key = f"{lib}.{table}"
        if key not in self._cols:
            try:
                d = self.db.describe_table(library=lib, table=table)
                d = pd.DataFrame({"name": d["name"].astype(str).str.lower(),
                                  "type": d["type"].astype(str).str.lower()})
                d.to_csv(SCHEMA / f"{key}.csv", index=False)
            except Exception as e:
                self.rollback()
                log(f"  cannot describe {key}: {short(e)}")
                d = pd.DataFrame(columns=["name", "type"])
            self._cols[key] = d
        return self._cols[key]

    def colnames(self, lib, table):
        return self.cols(lib, table)["name"].tolist()

    def date_col(self, lib, table):
        c = self.cols(lib, table)
        for pref in ("date", "caldt", "dlycaldt", "exratedate", "datadate", "valuedate", "trade_date"):
            if pref in c["name"].values:
                return pref
        hit = c[c["type"].str.contains("date|timestamp")]
        if len(hit):
            return hit["name"].iloc[0]
        hit = c[c["name"].str.contains("date")]
        return hit["name"].iloc[0] if len(hit) else None


# ----------------------------------------------------------------- batched pull
def pull(w, job, batches, sql_for, rows, refresh=()):
    """
    Pull a job batch by batch. sql_for(batch) returns the SQL (or None to skip).
    Each batch streams in pieces of `rows`; every piece is appended and reported.
    A finished batch is saved as _parts/<job>/<batch>.csv and skipped on later runs,
    except batches listed in `refresh` (e.g. the current year), which are re-pulled.
    """
    pdir = PARTS / job
    pdir.mkdir(parents=True, exist_ok=True)
    n = len(batches)
    todo = [b for b in batches if b in refresh or not (pdir / f"{b}.csv").exists()]
    log(f"[{job}] {n} batches, {n - len(todo)} already saved, {len(todo)} to pull")
    job_rows, t_job, done = 0, time.time(), 0
    for i, b in enumerate(batches, 1):
        final = pdir / f"{b}.csv"
        if b not in todo:
            continue
        sql = sql_for(b)
        if sql is None:
            continue
        tmp = pdir / f"{b}.csv.tmp"
        tmp.unlink(missing_ok=True)
        got, piece, t_b = 0, 0, time.time()
        try:
            for df in w.db.raw_sql(sql, chunksize=rows, return_iter=True):
                if df is None or df.empty:
                    continue
                piece += 1
                df.to_csv(tmp, mode="a", header=not tmp.exists(), index=False)
                got += len(df)
                log(f"[{job}] batch {i}/{n} ({b}) piece {piece}: +{len(df):,} rows written "
                    f"({got:,} in batch, {(time.time() - t_b):.0f}s)")
        except KeyboardInterrupt:
            tmp.unlink(missing_ok=True)
            log(f"[{job}] stopped by you during batch {b}; rerun to resume")
            raise
        except Exception as e:
            w.rollback()
            tmp.unlink(missing_ok=True)
            FAILED.append((job, b, short(e)))
            log(f"[{job}] batch {i}/{n} ({b}) FAILED, will retry next run: {short(e)}")
            continue
        if got:
            tmp.replace(final)
        else:
            final.write_text("", encoding="utf-8")      # empty batch, marked done
        done += 1
        job_rows += got
        left = len(todo) - done
        eta = (time.time() - t_job) / done * left
        log(f"[{job}] batch {i}/{n} ({b}) SAVED {got:,} rows -> {final.relative_to(HERE)}  "
            f"| job {job_rows:,} rows, {done}/{len(todo)} batches, ETA {hms(eta)}")
    return combine(job)


def combine(job):
    pdir = PARTS / job
    files = sorted(p for p in pdir.glob("*.csv") if p.stat().st_size > 0)
    if not files:
        log(f"[{job}] no data saved")
        return None
    out = OUT / f"{job}.csv"
    tmp = OUT / f"{job}.csv.tmp"
    rows = 0
    cols = None
    for k, f in enumerate(files):
        df = pd.read_csv(f, low_memory=False)
        if cols is None:
            cols = list(df.columns)
        df = df.reindex(columns=cols + [c for c in df.columns if c not in cols])
        df.to_csv(tmp, mode="a" if k else "w", header=(k == 0), index=False)
        rows += len(df)
    tmp.replace(out)
    log(f"[{job}] COMBINED {len(files)} batches, {rows:,} rows -> {out.relative_to(HERE)}")
    return out


def by_year(w, job, lib, table, rows, where="", cols="*"):
    """Yearly batches of one table, from START to today."""
    if not w.has(lib, table):
        log(f"[{job}] {lib}.{table} not found, skipped")
        return None
    dc = w.date_col(lib, table)
    if dc is None:
        return single(w, job, f"SELECT {cols} FROM {lib}.{table}", rows)
    extra = f" AND ({where})" if where else ""

    def sql(y):
        y = int(y)
        return (f"SELECT {cols} FROM {lib}.{table} WHERE {dc} >= '{y}-01-01' "
                f"AND {dc} < '{y + 1}-01-01'{extra} ORDER BY {dc}")
    return pull(w, job, YEARS, sql, rows, refresh={str(THIS_YEAR)})


def single(w, job, sql, rows, refresh=True):
    return pull(w, job, ["all"], lambda _: sql, rows, refresh={"all"} if refresh else ())


# ----------------------------------------------------------------- jobs
def job_frb(w, rows):
    for t in ("fx_daily", "rates_daily"):
        by_year(w, f"frb_{t}", "frb", t, rows)
    for t in ("fx_monthly", "rates_monthly"):
        if w.has("frb", t):
            dc = w.date_col("frb", t)
            cond = f" WHERE {dc} >= '{START}'" if dc else ""
            single(w, f"frb_{t}", f"SELECT * FROM frb.{t}{cond}", rows)


def job_ff(w, rows):
    for t in ("factors_daily", "fivefactors_daily"):
        by_year(w, f"ff_{t}", "ff", t, rows)
    for t in ("factors_monthly", "fivefactors_monthly"):
        if w.has("ff", t):
            dc = w.date_col("ff", t)
            cond = f" WHERE {dc} >= '{START}'" if dc else ""
            single(w, f"ff_{t}", f"SELECT * FROM ff.{t}{cond}", rows)


def job_vix(w, rows):
    cands = [t for t in ("cboe",) if w.has("cboe", t)] + [t for t in w.tables("cboe") if "vix" in t]
    if not cands:
        log("[vix] no VIX table found in cboe")
        return
    log(f"[vix] using cboe.{cands[0]}")
    by_year(w, "cboe_vix", "cboe", cands[0], rows)


def job_macrofin(w, rows):
    if w.has("macrofin", "fxdata"):
        w.cols("macrofin", "fxdata")
        single(w, "macrofin_fxdata", "SELECT * FROM macrofin.fxdata", rows)
    else:
        log("[macrofin] macrofin.fxdata not found")


def first_existing(w, lib, options):
    """options: list of (table, *required columns). Returns the first whose columns all exist."""
    for opt in options:
        t, need = opt[0], opt[1:]
        if w.has(lib, t) and all(c in w.colnames(lib, t) for c in need):
            return opt
    return None


def job_crsp(w, rows):
    tickers = PROJECT_ETFS + FX_ETFS
    names = first_existing(w, "crsp", [("stksecurityinfohist", "permno", "ticker", "secinfoenddt"),
                                        ("stocknames_v2", "permno", "ticker", "nameenddt"),
                                        ("stocknames", "permno", "ticker", "nameenddt"),
                                        ("dsenames", "permno", "ticker", "nameendt")])
    if names is None:
        log("[crsp] no ticker-to-PERMNO table found; skipped")
        return
    t_names, _, _, endcol = names
    out = single(w, "crsp_ticker_map",
                 f"SELECT * FROM crsp.{t_names} WHERE ticker IN ({sql_list(tickers)})", rows)
    if out is None:
        return
    m = pd.read_csv(out, low_memory=False)
    m.columns = [c.lower() for c in m.columns]
    m[endcol] = pd.to_datetime(m[endcol], errors="coerce")
    pick = m.sort_values(endcol).groupby("ticker").tail(1)            # latest PERMNO per ticker
    permnos = sorted(pick["permno"].astype(int).unique())
    log(f"[crsp] PERMNOs: " + ", ".join(f"{r.ticker}={int(r.permno)}" for r in pick.itertuples()))
    missing = sorted(set(tickers) - set(pick["ticker"]))
    if missing:
        log(f"[crsp] tickers not found in CRSP: {missing}")
    price = first_existing(w, "crsp", [("dsf_v2", "permno", "dlycaldt"),
                                        ("stkdlysecuritydata", "permno", "dlycaldt"),
                                        ("dsf", "permno", "date")])
    if price is None:
        log("[crsp] no daily price table found; skipped")
        return
    if price[0] == "dsf":
        log("[crsp] only the legacy dsf table is available; it may stop at end-2024")
    by_year(w, "crsp_etf_daily", "crsp", price[0], rows, where=f"permno IN ({sql_list(permnos)})")


def job_optionm(w, rows):
    if not w.has("optionm", "securd"):
        log("[optionm] optionm.securd not found; skipped")
        return
    out = single(w, "optionm_secid_map",
                 f"SELECT * FROM optionm.securd WHERE ticker IN ({sql_list(FX_ETFS)})", rows)
    if out is None:
        return
    m = pd.read_csv(out, low_memory=False)
    m.columns = [c.lower() for c in m.columns]
    secids = sorted(m["secid"].astype(int).unique())
    log("[optionm] secids: " + ", ".join(f"{r.ticker}={int(r.secid)}" for r in m.itertuples()))
    years = [y for y in YEARS if w.has("optionm", f"stdopd{y}")]
    if not years:
        log("[optionm] no stdopd<year> tables found; skipped")
        return
    log(f"[optionm] standardised options available for {years[0]}-{years[-1]}")

    def sql(y):
        return (f"SELECT * FROM optionm.stdopd{y} WHERE secid IN ({sql_list(secids)}) "
                f"AND days IN ({', '.join(map(str, OPTION_DAYS))}) ORDER BY date, secid, days, cp_flag")
    pull(w, "optionm_fx_etf_std_iv", years, sql, rows, refresh={years[-1]})


def shared_key(w, lib, t1, t2):
    """The one column linking two tables: present in both and named like an id or code."""
    a, b = set(w.colnames(lib, t1)), set(w.colnames(lib, t2))
    ids = [c for c in a & b if re.search(r"(code|id|key|intcode|seriesid|series)$", c)]
    return ids[0] if len(ids) == 1 else None


def job_dsfx(w, rows):
    lib = next((l for l in ("tr_ds_equities", "trdstrm")
                if w.has(l, "ds2fxcode") and w.has(l, "ds2fxrate")), None)
    if lib is None:
        log("[dsfx] ds2fxcode/ds2fxrate not found; skipped")
        return
    out = single(w, "ds_fx_codes", f"SELECT * FROM {lib}.ds2fxcode", rows)
    if out is None:
        return
    codes = pd.read_csv(out, low_memory=False)
    codes.columns = [c.lower() for c in codes.columns]
    fc = next((c for c in codes.columns if "from" in c and "cur" in c), None)
    tc = next((c for c in codes.columns if "to" in c and "cur" in c), None)
    key = shared_key(w, lib, "ds2fxcode", "ds2fxrate")
    if not (fc and tc and key):
        log(f"[dsfx] could not identify from/to/key columns ({fc}, {tc}, {key}); "
            f"see _schema/{lib}.ds2fxcode.csv. Codes saved, rates not pulled")
        return
    f_, t_ = codes[fc].astype(str).str.upper(), codes[tc].astype(str).str.upper()
    keep = codes[(f_.isin(CURRENCIES) & t_.isin(CURRENCIES)) & (f_.isin({"USD", "SGD"}) | t_.isin({"USD", "SGD"}))]
    keep.to_csv(OUT / "ds_fx_codes_selected.csv", index=False)
    typecols = [c for c in codes.columns if "type" in c]
    for c in typecols:
        log(f"[dsfx] rate types in '{c}' among selected pairs: "
            + ", ".join(f"{k}={v}" for k, v in keep[c].astype(str).value_counts().head(20).items()))
    log(f"[dsfx] {len(keep)} currency-rate codes selected for USD/SGD and the hedged currencies")
    if keep.empty:
        return
    ids = sorted(keep[key].dropna().unique().tolist())
    by_year(w, "ds_fx_rates", lib, "ds2fxrate", rows, where=f"{key} IN ({sql_list(ids)})")


def ds_search(w, lib, terms, rows):
    """Search every text column that looks like a name/description; then pull values if linkable."""
    tables = w.tables(lib)
    if not tables:
        log(f"[dssearch] {lib} not available")
        return
    pattern = "|".join(f"({t})" for t in terms).replace("'", "''")
    plan = {}
    for t in tables:
        c = w.cols(lib, t)
        if set(c["name"]) & {"date_", "date", "perioddate", "exratedate", "valuedate"}:
            continue                     # time-series data tables: a text search scans every row (very slow)
        text = c[c["type"].str.contains("char|text") &
                 c["name"].str.contains("desc|name|title|mnem|label|series|dsc|curr")]["name"].tolist()
        if text:
            plan[t] = text
    log(f"[dssearch] {lib}: {len(plan)} of {len(tables)} tables have searchable text columns")

    def sql(t):
        cond = " OR ".join(f"{c} ~* '{pattern}'" for c in plan[t])
        return f"SELECT * FROM {lib}.{t} WHERE {cond} LIMIT 20000"
    job = f"ds_{lib}_matches"
    pull(w, job, sorted(plan), sql, rows)

    # values: for each metadata table with matches, find a data table linked by one id column
    for t in sorted(plan):
        f = PARTS / job / f"{t}.csv"
        if not f.exists() or f.stat().st_size == 0:
            continue
        hits = pd.read_csv(f, low_memory=False)
        hits.columns = [c.lower() for c in hits.columns]
        hits.to_csv(OUT / f"ds_{lib}_{t}_matches.csv", index=False)
        log(f"[dssearch] {lib}.{t}: {len(hits):,} matching series saved")
        links = []
        for d in tables:
            if d == t or w.date_col(lib, d) is None:
                continue
            k = shared_key(w, lib, t, d)
            if k and k in hits.columns:
                links.append((d, k))
        if len(links) != 1:
            log(f"[dssearch] {lib}.{t}: {len(links)} candidate data tables "
                f"({', '.join(d for d, _ in links) or 'none'}); needs manual mapping, values not pulled")
            continue
        d, k = links[0]
        ids = hits[k].dropna().astype(str).unique().tolist()
        if len(ids) > MAX_SERIES:
            log(f"[dssearch] {lib}.{t}: {len(ids)} series matched, pulling the first {MAX_SERIES}")
            ids = ids[:MAX_SERIES]
        dc = w.date_col(lib, d)
        groups = {f"keys_{i // KEYS_PER_BATCH + 1:03d}": ids[i:i + KEYS_PER_BATCH]
                  for i in range(0, len(ids), KEYS_PER_BATCH)}
        log(f"[dssearch] {lib}.{t} -> {lib}.{d} on '{k}': {len(ids)} series in {len(groups)} batches")
        pull(w, f"ds_{lib}_{d}_values", sorted(groups),
             lambda g: (f"SELECT * FROM {lib}.{d} WHERE CAST({k} AS text) IN ({sql_list(groups[g])}) "
                        f"AND {dc} >= '{START}' ORDER BY {k}, {dc}"), rows)


def job_dssearch(w, rows):
    ds_search(w, "tr_ds_econ", ECON_TERMS, rows)
    ds_search(w, "tr_ds_fut", FUT_TERMS, rows)


JOBS = {"frb": job_frb, "ff": job_ff, "vix": job_vix, "crsp": job_crsp, "optionm": job_optionm,
        "macrofin": job_macrofin, "dsfx": job_dsfx, "dssearch": job_dssearch}


# ----------------------------------------------------------------- main
def summary():
    lines = [f"WRDS pull finished {time.strftime('%Y-%m-%d %H:%M')}, run time {hms(time.time() - T0)}", ""]
    for f in sorted(OUT.glob("*.csv")):
        try:
            n = sum(1 for _ in open(f, encoding="utf-8", errors="ignore")) - 1
        except Exception:
            n = -1
        lines.append(f"  {f.name:<48} {n:>10,} rows")
    lines.append("")
    if FAILED:
        lines.append("Failed batches (rerun the same command to retry them):")
        lines += [f"  {j} / {b}: {e}" for j, b, e in FAILED]
    else:
        lines.append("No failed batches.")
    text = "\n".join(lines)
    (OUT / "_summary.txt").write_text(text + "\n", encoding="utf-8")
    return text


def main():
    ap = argparse.ArgumentParser(description="Pull the QF603 WRDS datasets in resumable batches.")
    ap.add_argument("--only", help=f"comma-separated jobs: {','.join(JOBS)}")
    ap.add_argument("--rows", type=int, default=25000, help="rows per streamed piece (progress line each piece)")
    ap.add_argument("--restart", action="store_true", help="delete saved batches and pull everything again")
    args = ap.parse_args()

    jobs = list(JOBS) if not args.only else [j.strip() for j in args.only.split(",") if j.strip()]
    bad = [j for j in jobs if j not in JOBS]
    if bad:
        sys.exit(f"Unknown job(s): {bad}. Choose from {list(JOBS)}")
    for d in (OUT, PARTS, SCHEMA):
        d.mkdir(parents=True, exist_ok=True)
    if args.restart and PARTS.exists():
        shutil.rmtree(PARTS)
        PARTS.mkdir()

    from wrds_access import connect
    db, user = connect(argparse.Namespace(user=None, reset=False, forget=False, no_save=False))
    w = W(db)
    log(f"Connected as {user}. Jobs: {', '.join(jobs)}. Pieces of {args.rows:,} rows. From {START}.")
    try:
        for k, j in enumerate(jobs, 1):
            log(f"=== job {k}/{len(jobs)}: {j} ===")
            try:
                JOBS[j](w, args.rows)
            except KeyboardInterrupt:
                raise
            except Exception as e:
                w.rollback()
                FAILED.append((j, "-", short(e)))
                log(f"=== job {j} stopped with an error, moving on: {short(e)}")
    except KeyboardInterrupt:
        log("Interrupted. Saved batches are kept; rerun the same command to resume.")
    finally:
        db.close()
        print("\n" + summary())
    return 0


if __name__ == "__main__":
    sys.exit(main())
