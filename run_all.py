"""Validate local licensed extracts, run the analysis and rebuild the report.

    python run_all.py --check-inputs   inspect local files without starting the analysis
    python run_all.py                  run all stages using data/wrds/
    python make_report.py              rebuild from summary tables only
"""
import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    "build_basket", "decompose_basket", "currency_exposure", "exposure_regressions",
    "hedge_basket", "hedge_inference", "dynamic_hedge", "optimal_hedge", "policy_comparison",
    "forward_pricing", "information_tests", "horse_race_oos", "garch_var", "scenarios_cases",
    "robustness", "extra_checks",
]

FX_FIELDS = {"exrateintcode", "exratedate", "midrate", "bidrate", "offerrate"}
REQUIRED = {
    "ds_etf_dsf.csv": {"infocode", "marketdate", "ri_usd", "ri", "currency"},
    "ds_index_values.csv": {"dsindexcode", "valuedate", "ri"},
    "ds_cmdy_values.csv": {"comcode", "date_", "close_"},
    "ds_fx_rates.csv": FX_FIELDS,
    "ds_fx_rates_basket.csv": FX_FIELDS,
    "frb_fx_daily.csv": {
        "date", "dtwexbgs", "dexszus", "dexsdus", "dexusuk", "dexuseu", "dexusal",
        "dexhkus", "dexkous", "dextaus", "dexinus", "dexsius", "dexjpus", "dexbzus",
        "dexmxus", "dexchus",
    },
    "brl_rates_monthly.csv": {"ecoseriesid", "perioddate", "series_value"},
    "us_rates_daily.csv": {"date", "tbill_4w"},
}


def preflight(folder):
    """Check CSV structure before any output changes. Stages validate time-series coverage."""
    errors = []
    for filename, required in REQUIRED.items():
        path = folder / filename
        if not path.is_file():
            errors.append(f"{filename}: file missing")
            continue
        try:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                rows = csv.reader(stream, strict=True)
                header = next(rows, [])
                if not header:
                    errors.append(f"{filename}: empty header")
                    continue
                missing = sorted(required.difference(header))
                if missing:
                    errors.append(f"{filename}: missing columns {', '.join(missing)}")
                if len(set(header)) != len(header):
                    errors.append(f"{filename}: duplicate column names")
                first = next((row for row in rows if row), None)
                if first is None or not any(field.strip() for field in first):
                    errors.append(f"{filename}: no data rows")
                elif len(first) != len(header):
                    errors.append(f"{filename}: first row width differs from header")
        except (OSError, UnicodeError, csv.Error) as exc:
            errors.append(f"{filename}: cannot read CSV ({type(exc).__name__})")
    if errors:
        raise SystemExit("Check licensed extracts in data/wrds/ (see docs/data_notes.md):\n  "
                         + "\n  ".join(errors))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check-inputs", action="store_true", help="check WRDS headers and first rows, then exit")
    args = parser.parse_args(argv)
    preflight(ROOT / "data" / "wrds")
    if args.check_inputs:
        print(f"Checked headers and first rows of {len(REQUIRED)} WRDS extracts.")
        return
    for folder in ("figures", "results"):
        (ROOT / "data" / folder).mkdir(parents=True, exist_ok=True)
    for stage in STEPS:
        start = time.monotonic()
        result = subprocess.run([sys.executable, str(ROOT / "pipeline" / f"{stage}.py")],
                                cwd=ROOT, capture_output=True, text=True)
        print(f"{stage:<24}{'ok' if result.returncode == 0 else 'FAILED'}  {time.monotonic() - start:5.0f}s", flush=True)
        if result.returncode:
            sys.exit(result.stderr[-3000:] or f"{stage} exited with status {result.returncode}")
    subprocess.run([sys.executable, str(ROOT / "make_report.py")], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
