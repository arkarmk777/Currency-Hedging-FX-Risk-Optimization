"""
fetch_basket_wrds.py -- pull the daily data for the GIC public-market replica basket from WRDS only.

From the project root with the optional wrds package installed and WRDS_USERNAME set:

    python pipeline/fetch_basket_wrds.py --only dsprobe      1. sample rows of the Datastream tables, 1 minute
    python pipeline/fetch_basket_wrds.py                     2. everything: dsprobe, dsetf, crsp, dsfx, frb, dsindex
    python pipeline/fetch_basket_wrds.py --only dsetf        3. rerun one job (saved batches are skipped)

Written against the Datastream (LSEG) schema saved in data/wrds/_schema/ on 28 Oct 2026:
  trdstrm.wrds_ds_names      infocode, isin, isin2, ticker, dsqtname, dssecname, isocurrcode, isprimqt, startdate, enddate
  trdstrm.wrds_ds2dsf        WRDS daily stock file: marketdate, currency, close, adjclose, ri (total-return index, local),
                             ret, ri_usd, ret_usd, cumadjfactor, mktcap  -- one table gives everything the basket needs
  trdstrm.ds2div             dividend events (divrate, effectivedate, paydate, isocurrcode), kept for checks
  trdstrm.ds2equityindex     index names (dsindexcode, indexdesc, isocurrcode, islocalcurrency)
  trdstrm.ds2indexdata       index values (dsindexcode, valuedate, pi_, ri, mv)

Jobs
  dsprobe  Three sample rows of each table above into data/wrds/_schema/_ds_samples.txt (shows ticker formats).
  dsetf    The ETFs in data/reference/targets.csv, matched in wrds_ds_names by ISIN, then by ticker + currency, then by
           a name regex + currency. Every candidate goes to data/wrds/ds_etf_candidates.csv with the chosen rows
           flagged, and the chosen set to ds_etf_chosen.json. Pulls wrds_ds2dsf and ds2div for the chosen infocodes
           from 2007. The price job name carries a hash of the chosen infocodes, so editing targets.csv and rerunning
           pulls the new codes' full history instead of reusing old yearly batches.
  crsp     CRSP daily file for the US funds (VTI, SPY, AGG, BND, TIP, BIL, DBC) with total returns, from 2006.
  dsfx     Datastream spot rates vs USD for BRL, MXN, SEK, ZAR (the first pull lacked them).
  frb      Federal Reserve H.10 FX and H.15 rates, last two calendar years re-pulled (vendor lag).
  dsindex  Splice indices (MSCI EMU, EURO STOXX 50, Euro Aggregate, NOMURA-BPI, Bloomberg Commodity, MSCI World,
           MSCI EM, Ibovespa, TOPIX and the other cell benchmarks): exact-name matches are pulled from ds2indexdata;
           a wider candidate list is saved for review without pulling.

Everything is read-only SQL. Output goes to data/wrds/ (git-ignored, licensed) using the batch, resume and log
machinery of fetch_wrds.py: rerun the same command after an interruption.
"""
import argparse
import hashlib
import json
import re
import shutil
import sys

import pandas as pd

from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fetch_wrds as fw                                   # noqa: E402  (shared helpers, log, batching)
from fetch_wrds import (W, log, short, sql_list, pull, by_year, single, first_existing,   # noqa: E402
                        shared_key, OUT, PARTS, SCHEMA, YEARS, THIS_YEAR, FAILED)

TARGETS = HERE.parent / "data" / "reference" / "targets.csv"
DS_LIBS = ("trdstrm", "tr_ds_equities")
ETF_YEARS = [y for y in YEARS if int(y) >= 2007]
US_FUNDS = ["VTI", "SPY", "AGG", "BND", "TIP", "BIL", "DBC"]
NEW_FX = {"BRL", "MXN", "SEK", "ZAR"}
PROBE_TABLES = ["wrds_ds_names", "wrds_ds2dsf", "ds2div", "ds2adj", "ds2equityindex", "ds2indexdata", "ds2indexlist"]

# Index names to pull in full. Datastream pads names with runs of spaces, hence \s+. Anchored, case-insensitive.
# These are the names that exist in ds2equityindex on this account (candidate review, 31 Oct 2026). MSCI standard
# indices, Bloomberg bond indices, NOMURA-BPI and commodity indices are NOT in that table: see job dssearch2.
INDEX_EXACT = [r"topix", r"brazil\s+bovespa", r"korea se kospi\s+200", r"ftse twse\s+taiwan 50", r"cnx nifty\s+\(50\)",
               r"straits times index l", r"omx stockholm 30\s+\(omxs30\)", r"hang seng china\s+enterprises",
               r"hang seng", r"euro stoxx 50\s+e", r"euro stoxx 50", r"msci emu e", r"msci world u\$", r"msci em u\$",
               r"s&p/asx 200", r"ftse 100", r"s&p 500 composite", r"switzerland smi\s*\(smi\)", r"smi"]
INDEX_LOOSE = [r"msci emu", r"euro stoxx", r"euro.?aggregate", r"nomura", r"bloomberg commodity", r"gsci", r"topix",
               r"bovespa", r"kospi", r"taiwan 50", r"nifty", r"hang seng", r"asx 200", r"omxs", r"gilts", r"tips\M",
               r"inflation.?linked", r"msci world\M", r"msci emerging", r"all.?share", r"straits", r"smi\M", r"ftse 100", r"s&p 500"]
# Bond, inflation-linked, commodity and MSCI benchmarks: searched in the economics and commodity modules
SEARCH2_PATTERN = (r"nomura|\mbpi\M|japan.*gov.*bond|\mjgb\M|euro.?aggregate|euro.*gov.*bond|iboxx|\mtips\M|inflation.?linked|"
                   r"index.?linked|global aggregate|u\.?s\.? aggregate|bloomberg commodity|\mgsci\M|msci (world|emu|em\M|emerging)|"
                   r"barclays|jp ?morgan gbi|ice bofa|merrill lynch|citi(group)? w(orld )?g(overnment )?b(ond )?i|ftse world government bond")


def ints(series):
    """Clean integer id list from a possibly float/str/NaN column."""
    return sorted(pd.to_numeric(series, errors="coerce").dropna().astype("int64").unique().tolist())


def ds_lib(w):
    for lib in DS_LIBS:
        if w.has(lib, "wrds_ds_names") and w.has(lib, "wrds_ds2dsf"):
            return lib
    return None


def preview(w, lib, table, n=3):
    try:
        return w.db.raw_sql(f"SELECT * FROM {lib}.{table} LIMIT {n}").to_string()
    except Exception as e:
        w.rollback()
        return f"cannot read: {short(e)}"


def load_targets():
    t = pd.read_csv(TARGETS, dtype=str).fillna("")
    need = ("ticker", "currency", "isin", "name_regex", "cell", "role")
    miss = [c for c in need if c not in t.columns]
    if miss:
        sys.exit(f"targets.csv is missing the column(s) {miss}")
    return t


# ----------------------------------------------------------------- job: probe
def job_dsprobe(w, rows):
    lines = []
    for lib in DS_LIBS:
        tabs = w.tables(lib)
        lines.append(f"{lib}: {len(tabs)} tables\n  " + ", ".join(tabs))
    (SCHEMA / "_ds_tables.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    lib = ds_lib(w)
    if lib is None:
        log("[dsprobe] wrds_ds_names / wrds_ds2dsf not readable in trdstrm or tr_ds_equities; dsetf will skip")
        return
    out = []
    for t in PROBE_TABLES:
        if w.has(lib, t):
            cols = w.colnames(lib, t)
            out.append(f"=== {lib}.{t}\ncolumns: {', '.join(cols)}\n{preview(w, lib, t)}\n")
            log(f"[dsprobe] {lib}.{t}: {len(cols)} columns")
    (SCHEMA / "_ds_samples.txt").write_text("\n".join(out), encoding="utf-8")
    log("[dsprobe] sample rows -> _schema/_ds_samples.txt")


# ----------------------------------------------------------------- job: Datastream ETFs
def lookup(w, lib, sql, label):
    try:
        df = w.db.raw_sql(sql)
    except Exception as e:
        w.rollback()
        log(f"[dsetf] {label}: query failed: {short(e)}")
        return pd.DataFrame()
    df.columns = [c.lower() for c in df.columns]
    return df


def match_one(w, lib, tg, names_cols):
    """Candidates for one target from wrds_ds_names: ISIN, then ticker+currency, then name regex+currency."""
    cur = tg.currency.upper()
    has_cur = "isocurrcode" in names_cols
    cur_sql = f" AND upper(isocurrcode) = '{cur}'" if (has_cur and cur) else ""
    isins = [i.upper() for i in re.split(r"[;, ]+", tg.isin) if re.fullmatch(r"[A-Z0-9]{12}", i.upper())]
    found = pd.DataFrame()
    if isins:
        cols = [c for c in ("isin", "isin2") if c in names_cols]
        cond = " OR ".join(f"upper({c}) IN ({sql_list(isins)})" for c in cols)
        found = lookup(w, lib, f"SELECT * FROM {lib}.wrds_ds_names WHERE {cond}", tg.ticker)
        found["match_via"] = "isin"
    if found.empty and "ticker" in names_cols and tg.ticker:
        found = lookup(w, lib, f"SELECT * FROM {lib}.wrds_ds_names WHERE upper(ticker) = '{tg.ticker.upper()}'{cur_sql}", tg.ticker)
        found["match_via"] = "ticker+currency"
    if found.empty and tg.name_regex:
        pat = tg.name_regex.replace("'", "''")
        found = lookup(w, lib, f"SELECT * FROM {lib}.wrds_ds_names WHERE (dsqtname ~* '{pat}' OR dssecname ~* '{pat}'){cur_sql}", tg.ticker)
        found["match_via"] = "name+currency"
    return found


def choose(found, cur):
    """Prefer the target currency, then the primary quote, else keep everything."""
    pick = found
    if cur and "isocurrcode" in pick.columns:
        m = pick["isocurrcode"].astype(str).str.upper() == cur
        if m.any():
            pick = pick[m]
    if "isprimqt" in pick.columns:
        m = pd.to_numeric(pick["isprimqt"], errors="coerce") == 1
        if m.any():
            pick = pick[m]
    return set(ints(pick["infocode"]))


def match_targets(w, lib, targets):
    names_cols = w.colnames(lib, "wrds_ds_names")
    cands, chosen_all = [], set()
    for tg in targets.itertuples():
        try:
            found = match_one(w, lib, tg, names_cols)
            if found.empty:
                log(f"[dsetf] {tg.ticker} ({tg.cell}, {tg.currency}): NO MATCH. Fix the ISIN or widen name_regex in targets.csv")
                cands.append(pd.DataFrame([{"target_ticker": tg.ticker, "target_cell": tg.cell, "target_role": tg.role,
                                            "target_currency": tg.currency, "target_isin": tg.isin, "infocode": pd.NA,
                                            "match_via": "none", "chosen": False}]))
                continue
            chosen = choose(found, tg.currency.upper())
            found = found.copy()
            found["infocode"] = pd.to_numeric(found["infocode"], errors="coerce").astype("Int64")
            found["chosen"] = found["infocode"].isin(list(chosen))
            for k, v in (("target_isin", tg.isin), ("target_currency", tg.currency), ("target_role", tg.role),
                         ("target_cell", tg.cell), ("target_ticker", tg.ticker)):
                found.insert(0, k, v)
            if "isocurrcode" in found.columns:
                cur_chosen = set(found.loc[found["chosen"], "isocurrcode"].astype(str).str.upper())
                if tg.currency and cur_chosen and tg.currency.upper() not in cur_chosen:
                    log(f"[dsetf] {tg.ticker}: WARNING chosen listing(s) trade in {sorted(cur_chosen)}, target currency {tg.currency}")
            log(f"[dsetf] {tg.ticker}: {found['infocode'].nunique()} candidate(s), chosen {sorted(chosen)} via {found['match_via'].iloc[0]}")
            chosen_all |= chosen
            cands.append(found)
        except Exception as e:
            w.rollback()
            log(f"[dsetf] {tg.ticker}: skipped after an error: {short(e)}")
            cands.append(pd.DataFrame([{"target_ticker": tg.ticker, "target_cell": tg.cell, "target_role": tg.role,
                                        "target_currency": tg.currency, "target_isin": tg.isin, "infocode": pd.NA,
                                        "match_via": "error", "chosen": False}]))
    cands = pd.concat(cands, ignore_index=True)
    cands.to_csv(OUT / "ds_etf_candidates.csv", index=False)
    chosen_all = sorted(chosen_all)
    (OUT / "ds_etf_chosen.json").write_text(json.dumps(chosen_all), encoding="utf-8")
    n_none = int((cands["match_via"].isin(["none", "error"])).sum())
    log(f"[dsetf] candidates -> ds_etf_candidates.csv; {len(chosen_all)} infocodes chosen, {n_none} target(s) unmatched")
    return cands, chosen_all


def job_dsetf(w, rows):
    lib = ds_lib(w)
    if lib is None:
        log("[dsetf] Datastream names/daily tables not found; skipped")
        return
    targets = load_targets()
    cands, infocodes = match_targets(w, lib, targets)
    if not infocodes:
        return
    ids = sql_list(infocodes)
    tag = hashlib.sha1(",".join(map(str, infocodes)).encode()).hexdigest()[:8]
    log(f"[dsetf] daily file for {len(infocodes)} infocodes, job ds_etf_dsf_{tag} (new tag = new history pull)")
    pull(w, f"ds_etf_dsf_{tag}", ETF_YEARS,
         lambda y: (f"SELECT * FROM {lib}.wrds_ds2dsf WHERE infocode IN ({ids}) AND marketdate >= '{y}-01-01' "
                    f"AND marketdate < '{int(y) + 1}-01-01' ORDER BY infocode, marketdate"),
         rows, refresh={str(THIS_YEAR)})
    src = OUT / f"ds_etf_dsf_{tag}.csv"
    if src.exists():
        shutil.copyfile(src, OUT / "ds_etf_dsf.csv")
        log("[dsetf] copied to ds_etf_dsf.csv (stable name for the builder)")
    if w.has(lib, "ds2div"):
        single(w, f"ds_etf_div_{tag}", f"SELECT * FROM {lib}.ds2div WHERE infocode IN ({ids}) ORDER BY infocode, effectivedate", rows)
    if w.has(lib, "ds2adj"):
        single(w, f"ds_etf_adj_{tag}", f"SELECT * FROM {lib}.ds2adj WHERE infocode IN ({ids}) ORDER BY infocode, adjdate", rows)


# ----------------------------------------------------------------- job: CRSP US funds
def job_crsp(w, rows):
    names = first_existing(w, "crsp", [("stksecurityinfohist", "permno", "ticker", "secinfoenddt"),
                                        ("stocknames_v2", "permno", "ticker", "nameenddt"),
                                        ("stocknames", "permno", "ticker", "nameenddt"),
                                        ("dsenames", "permno", "ticker", "nameendt")])
    if names is None:
        log("[crsp] no ticker-to-PERMNO table found; skipped")
        return
    t_names, _, _, endcol = names
    out = single(w, "crsp_basket_map", f"SELECT * FROM crsp.{t_names} WHERE ticker IN ({sql_list(US_FUNDS)})", rows)
    if out is None:
        return
    m = pd.read_csv(out, low_memory=False)
    m.columns = [c.lower() for c in m.columns]
    m[endcol] = pd.to_datetime(m[endcol], errors="coerce")
    pick = m.sort_values(endcol).groupby("ticker").tail(1)
    permnos = ints(pick["permno"])
    log("[crsp] PERMNOs: " + ", ".join(f"{r.ticker}={int(r.permno)}" for r in pick.itertuples()))
    missing = sorted(set(US_FUNDS) - set(pick["ticker"]))
    if missing:
        log(f"[crsp] tickers not found in CRSP: {missing}")
    price = first_existing(w, "crsp", [("dsf_v2", "permno", "dlycaldt"),
                                        ("stkdlysecuritydata", "permno", "dlycaldt"),
                                        ("dsf", "permno", "date")])
    if price is None:
        log("[crsp] no daily price table found; skipped")
        return
    by_year(w, "crsp_basket_daily", "crsp", price[0], rows, where=f"permno IN ({sql_list(permnos)})")


# ----------------------------------------------------------------- job: Datastream FX, new currencies
def job_dsfx(w, rows):
    lib = next((l for l in ("tr_ds_equities", "trdstrm") if w.has(l, "ds2fxcode") and w.has(l, "ds2fxrate")), None)
    if lib is None:
        log("[dsfx] ds2fxcode/ds2fxrate not found; skipped")
        return
    codes_path = OUT / "ds_fx_codes.csv"
    if not codes_path.exists():
        if single(w, "ds_fx_codes", f"SELECT * FROM {lib}.ds2fxcode", rows) is None or not codes_path.exists():
            log("[dsfx] could not pull ds2fxcode; skipped")
            return
    codes = pd.read_csv(codes_path, low_memory=False)
    codes.columns = [c.lower() for c in codes.columns]
    fc = next((c for c in codes.columns if "from" in c and "cur" in c), None)
    tc = next((c for c in codes.columns if "to" in c and "cur" in c), None)
    key = shared_key(w, lib, "ds2fxcode", "ds2fxrate")
    if not (fc and tc and key):
        log(f"[dsfx] could not identify from/to/key columns ({fc}, {tc}, {key}); skipped")
        return
    f_, t_ = codes[fc].astype(str).str.upper(), codes[tc].astype(str).str.upper()
    keep = codes[(f_.isin(NEW_FX) & (t_ == "USD")) | (t_.isin(NEW_FX) & (f_ == "USD"))]
    keep.to_csv(OUT / "ds_fx_codes_basket.csv", index=False)
    log(f"[dsfx] {len(keep)} codes for {sorted(NEW_FX)} vs USD -> ds_fx_codes_basket.csv")
    if keep.empty:
        return
    ids = ints(keep[key])
    by_year(w, "ds_fx_rates_basket", lib, "ds2fxrate", rows, where=f"{key} IN ({sql_list(ids)})")


# ----------------------------------------------------------------- job: FRB refresh
def job_frb(w, rows):
    for job in ("frb_fx_daily", "frb_rates_daily"):
        for y in (THIS_YEAR - 1, THIS_YEAR):
            (PARTS / job / f"{y}.csv").unlink(missing_ok=True)      # vendor lag: re-pull the last two years
    fw.job_frb(w, rows)


# ----------------------------------------------------------------- job: splice indices
def job_dsindex(w, rows):
    lib = next((l for l in DS_LIBS if w.has(l, "ds2equityindex") and w.has(l, "ds2indexdata")), None)
    if lib is None:
        log("[dsindex] ds2equityindex / ds2indexdata not found; splice indices must come from elsewhere. Skipped")
        return
    loose = "|".join(INDEX_LOOSE)
    try:
        cand = w.db.raw_sql(f"SELECT * FROM {lib}.ds2equityindex WHERE indexdesc ~* '{loose}' ORDER BY indexdesc")
    except Exception as e:
        w.rollback()
        log(f"[dsindex] candidate search failed: {short(e)}")
        return
    cand.columns = [c.lower() for c in cand.columns]
    exact = "|".join(f"^({p})$" for p in INDEX_EXACT)
    cand["exact"] = cand["indexdesc"].astype(str).str.contains(exact, case=False, regex=True, na=False)
    cand.to_csv(OUT / "ds_index_candidates.csv", index=False)
    ids = ints(cand.loc[cand["exact"], "dsindexcode"])
    log(f"[dsindex] {len(cand)} loose candidates saved -> ds_index_candidates.csv; {len(ids)} exact-name indices to pull")
    if not ids:
        log("[dsindex] no exact-name match: review ds_index_candidates.csv, add the right names to INDEX_EXACT, rerun --only dsindex")
        return
    tag = hashlib.sha1(",".join(map(str, ids)).encode()).hexdigest()[:8]
    pull(w, f"ds_index_values_{tag}", ETF_YEARS,
         lambda y: (f"SELECT * FROM {lib}.ds2indexdata WHERE dsindexcode IN ({sql_list(ids)}) AND valuedate >= '{y}-01-01' "
                    f"AND valuedate < '{int(y) + 1}-01-01' ORDER BY dsindexcode, valuedate"),
         rows, refresh={str(THIS_YEAR)})
    src = OUT / f"ds_index_values_{tag}.csv"
    if src.exists():
        shutil.copyfile(src, OUT / "ds_index_values.csv")
    if w.has(lib, "ds2indexdatatype"):
        single(w, f"ds_index_types_{tag}", f"SELECT * FROM {lib}.ds2indexdatatype WHERE dsindexcode IN ({sql_list(ids)})", rows)


# ----------------------------------------------------------------- job: search the econ and commodity modules
def job_dssearch2(w, rows):
    """Candidate lists only (no values): bond, inflation-linked, commodity and MSCI benchmark series that the equity
    index table lacks. Review the two CSVs, then tell the builder which series ids to pull."""
    done = False
    if w.has("tr_ds_econ", "wrds_ecoinfo"):
        try:
            df = w.db.raw_sql("SELECT ecoseriesid, dsmnemonic, desc_english, currcode, currcodedesc, freqcode, unitcodedesc, "
                              f"srccodedesc, startdate, mktdesc FROM tr_ds_econ.wrds_ecoinfo WHERE desc_english ~* '{SEARCH2_PATTERN}' "
                              "ORDER BY desc_english")
            df.to_csv(OUT / "ds_econ_index_candidates.csv", index=False)
            log(f"[dssearch2] tr_ds_econ.wrds_ecoinfo: {len(df)} candidate series -> ds_econ_index_candidates.csv")
            done = True
        except Exception as e:
            w.rollback(); log(f"[dssearch2] econ search failed: {short(e)}")
    for lib in DS_LIBS:
        if w.has(lib, "wrds_cmdy_info"):
            try:
                df = w.db.raw_sql(f"SELECT * FROM {lib}.wrds_cmdy_info WHERE name ~* '{SEARCH2_PATTERN}' OR dsname ~* '{SEARCH2_PATTERN}' "
                                  f"OR comdesc ~* '{SEARCH2_PATTERN}' ORDER BY name")
                df.to_csv(OUT / "ds_cmdy_index_candidates.csv", index=False)
                log(f"[dssearch2] {lib}.wrds_cmdy_info: {len(df)} candidate series -> ds_cmdy_index_candidates.csv")
                done = True
            except Exception as e:
                w.rollback(); log(f"[dssearch2] commodity search failed: {short(e)}")
            break
    if not done:
        log("[dssearch2] neither tr_ds_econ.wrds_ecoinfo nor wrds_cmdy_info readable; nothing searched")


# ----------------------------------------------------------------- job: commodity-module index series
# comcode -> what it is (from ds_cmdy_index_candidates.csv, 31 Oct 2026). wrds_cmdy_data holds only close_ for these.
CMDY_SERIES = {8825: "Bloomberg Commodity Index (excess return, DJUBSER)",
               1901: "S&P GSCI Total Return (GSCITOT)", 1900: "S&P GSCI Excess Return (GSCIEXR)",
               13697: "Barclays JGB 10yr Future Excess Return, JPY (yen bond splice before 2017-12)",
               13696: "Barclays Euro-Bund Future Index, EUR", 13698: "Barclays US 10 Year Treasury Future Index, USD"}


def job_dscmdy(w, rows):
    lib = next((l for l in DS_LIBS if w.has(l, "wrds_cmdy_data")), None)
    if lib is None:
        log("[dscmdy] wrds_cmdy_data not found; skipped")
        return
    ids = sorted(CMDY_SERIES)
    pd.DataFrame([{"comcode": k, "series": v} for k, v in CMDY_SERIES.items()]).to_csv(OUT / "ds_cmdy_series.csv", index=False)
    pull(w, "ds_cmdy_values", ETF_YEARS,
         lambda y: (f"SELECT comcode, date_, open_, close_, high, low FROM {lib}.wrds_cmdy_data WHERE comcode IN ({sql_list(ids)}) "
                    f"AND date_ >= '{y}-01-01' AND date_ < '{int(y) + 1}-01-01' ORDER BY comcode, date_"),
         rows, refresh={str(THIS_YEAR)})
    if w.has(lib, "wrds_cmdy_info"):
        single(w, "ds_cmdy_info_selected", f"SELECT * FROM {lib}.wrds_cmdy_info WHERE comcode IN ({sql_list(ids)})", rows)


JOBS = {"dsprobe": job_dsprobe, "dsetf": job_dsetf, "crsp": job_crsp, "dsfx": job_dsfx,
        "frb": job_frb, "dsindex": job_dsindex, "dssearch2": job_dssearch2, "dscmdy": job_dscmdy}


def main():
    ap = argparse.ArgumentParser(description="Pull the daily basket data from WRDS in resumable batches.")
    ap.add_argument("--only", help=f"comma-separated jobs: {','.join(JOBS)}")
    ap.add_argument("--rows", type=int, default=25000, help="rows per streamed piece")
    ap.add_argument("--restart", action="store_true", help="delete this script's saved batches and pull again")
    a = ap.parse_args()
    jobs = list(JOBS) if not a.only else [j.strip() for j in a.only.split(",") if j.strip()]
    bad = [j for j in jobs if j not in JOBS]
    if bad:
        sys.exit(f"Unknown job(s): {bad}. Choose from {list(JOBS)}")
    if not TARGETS.exists():
        sys.exit(f"{TARGETS} not found")
    for d in (OUT, PARTS, SCHEMA):
        d.mkdir(parents=True, exist_ok=True)
    if a.restart:
        for pat in ("ds_etf_*", "crsp_basket_*", "ds_fx_*basket*", "ds_index_*"):
            for d in PARTS.glob(pat):
                shutil.rmtree(d, ignore_errors=True)
    from wrds_access import connect
    db, user = connect(argparse.Namespace(user=None, reset=False, forget=False, no_save=False))
    w = W(db)
    log(f"Connected as {user}. Basket jobs: {', '.join(jobs)}. Pieces of {a.rows:,} rows.")
    try:
        for k, j in enumerate(jobs, 1):
            log(f"=== basket job {k}/{len(jobs)}: {j} ===")
            try:
                JOBS[j](w, a.rows)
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
        print("\n" + fw.summary())
    return 0


if __name__ == "__main__":
    sys.exit(main())
