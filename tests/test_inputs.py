"""Offline checks for local input validation and the optional WRDS adapter."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_all  # noqa: E402
from pipeline.wrds_access import connect  # noqa: E402


@pytest.fixture
def extracts(tmp_path, monkeypatch):
    folder = tmp_path / "data" / "wrds"
    folder.mkdir(parents=True)
    monkeypatch.setattr(run_all, "ROOT", tmp_path)
    for filename, fields in run_all.REQUIRED.items():
        header = sorted(fields) + ["vendor_extra"]
        (folder / filename).write_text(
            ",".join(header) + "\n" + ",".join(["1"] * len(header)) + "\n",
            encoding="utf-8-sig",
        )
    return folder


def test_check_only_has_no_side_effects(extracts, monkeypatch, capsys):
    monkeypatch.setattr(run_all.subprocess, "run", lambda *a, **k: pytest.fail("started pipeline"))
    run_all.main(["--check-inputs"])
    assert "8 WRDS extracts" in capsys.readouterr().out
    assert not (extracts.parent / "results").exists()


def test_all_missing_inputs_reported_before_writing(extracts):
    (extracts / "brl_rates_monthly.csv").unlink()
    (extracts / "ds_fx_rates.csv").write_text("midrate\n1\n")
    (extracts / "frb_fx_daily.csv").write_text("date\n")
    with pytest.raises(SystemExit) as error:
        run_all.main([])
    message = str(error.value)
    assert "brl_rates_monthly.csv: file missing" in message
    assert "ds_fx_rates.csv: missing columns" in message and "offerrate" in message
    assert "frb_fx_daily.csv: no data rows" in message and "dtwexbgs" in message
    assert not (extracts.parent / "figures").exists()


@pytest.mark.parametrize(("contents", "reason"), [
    ("", "empty header"),
    ("date,tbill_4w,tbill_4w\n1,2,3", "duplicate column names"),
    ("date,tbill_4w\n1", "first row width"),
    ('date,tbill_4w\n"1,2', "cannot read CSV"),
])
def test_malformed_csv(extracts, contents, reason):
    (extracts / "us_rates_daily.csv").write_text(contents)
    with pytest.raises(SystemExit, match=reason):
        run_all.preflight(extracts)


def test_policy_precedes_var():
    stages = run_all.STEPS
    assert stages.index("optimal_hedge") + 1 == stages.index("policy_comparison") < stages.index("garch_var")


def test_optional_client_missing_login(monkeypatch):
    monkeypatch.delenv("WRDS_USERNAME", raising=False)
    monkeypatch.setitem(sys.modules, "wrds", None)
    with pytest.raises(SystemExit, match="WRDS_USERNAME"):
        connect(SimpleNamespace(user=None))
    monkeypatch.setenv("WRDS_USERNAME", "demo")
    with pytest.raises(SystemExit, match="pip install wrds"):
        connect(SimpleNamespace(user=None))


def test_fetch_passes_only_username(monkeypatch):
    monkeypatch.setitem(sys.modules, "wrds", SimpleNamespace(Connection=lambda **kwargs: kwargs))
    monkeypatch.setenv("WRDS_USERNAME", " demo ")
    assert connect(SimpleNamespace(user=None)) == ({"wrds_username": "demo"}, "demo")
