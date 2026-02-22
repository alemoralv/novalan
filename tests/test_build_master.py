from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from pandas.api.types import is_datetime64_any_dtype, is_float_dtype, is_integer_dtype

from src.ingest.build_master import extract_micron, map_micron_bucket


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


@pytest.fixture(scope="module")
def build_outputs() -> dict[str, pd.DataFrame]:
    result = subprocess.run(
        [sys.executable, "-m", "src.ingest.build_master"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"build_master fallo:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"

    master = pd.read_csv(PROCESSED_DIR / "master_weekly_usd.csv", parse_dates=["date"])
    ops = pd.read_csv(
        PROCESSED_DIR / "ops_purchases.csv",
        parse_dates=["date", "fecha_embarque", "fecha_llegada"],
    )
    pending = pd.read_csv(
        PROCESSED_DIR / "pending_contracts.csv",
        parse_dates=["date", "fecha_estimada_embarque"],
    )
    return {"master": master, "ops": ops, "pending": pending}


def test_master_schema(build_outputs: dict[str, pd.DataFrame]) -> None:
    master = build_outputs["master"]
    expected_columns = [
        "date",
        "audusd",
        "emi_aud",
        "emi_usd",
        "mic_17_aud",
        "mic_17_usd",
        "mic_18_aud",
        "mic_18_usd",
        "mic_19_aud",
        "mic_19_usd",
        "mic_20_aud",
        "mic_20_usd",
        "mic_21_aud",
        "mic_21_usd",
        "mic_22_aud",
        "mic_22_usd",
        "mic_23_aud",
        "mic_23_usd",
        "mic_17_usd_pct_chg",
        "mic_18_usd_pct_chg",
        "mic_19_usd_pct_chg",
        "mic_20_usd_pct_chg",
        "mic_21_usd_pct_chg",
        "mic_22_usd_pct_chg",
        "mic_23_usd_pct_chg",
        "emi_usd_pct_chg",
    ]
    assert list(master.columns) == expected_columns
    assert is_datetime64_any_dtype(master["date"])
    assert is_integer_dtype(master["emi_aud"]) or is_float_dtype(master["emi_aud"])
    for col in [c for c in master.columns if c not in {"date", "emi_aud"}]:
        assert is_float_dtype(master[col]), f"{col} debe ser float"


def test_master_no_nulls_core(build_outputs: dict[str, pd.DataFrame]) -> None:
    master = build_outputs["master"]
    assert master["date"].notna().all()
    assert master["audusd"].notna().all()
    assert master["emi_usd"].notna().all()

    for mic in [17, 18, 19, 20, 21, 22]:
        col = f"mic_{mic}_usd"
        null_mask = master[col].isna()
        if null_mask.any():
            # Permitimos huecos pequenos y preferentemente al inicio.
            assert null_mask.mean() <= 0.03
            assert null_mask[5:].sum() == 0


def test_master_date_range(build_outputs: dict[str, pd.DataFrame]) -> None:
    master = build_outputs["master"]
    assert master["date"].min() >= pd.Timestamp("2022-07-01")
    assert master["date"].max() >= pd.Timestamp("2026-02-01")


def test_master_row_count(build_outputs: dict[str, pd.DataFrame]) -> None:
    master = build_outputs["master"]
    assert 155 <= len(master) <= 170


def test_ops_micron_extraction() -> None:
    micron_bucket_map = {20.5: 20, 21.0: 21, 23.5: 23}
    examples = {
        "Lana Peinada 20.5 M  T-39": (20.5, 20),
        "Lana Peinada 21.0 M  T-SW": (21.0, 21),
        "Lana Peinada 23.5 M  T-80": (23.5, 23),
    }
    for value, expected in examples.items():
        micron = extract_micron(value)
        bucket = map_micron_bucket(micron, micron_bucket_map)
        assert micron == expected[0]
        assert bucket == expected[1]


def test_ops_only_lana_peinada(build_outputs: dict[str, pd.DataFrame]) -> None:
    ops = build_outputs["ops"]
    banned = ["Poliester", "Acrilico", "Elastano", "Nylon", "Seda"]
    identifiers = ops["identificacion"].fillna("")
    for token in banned:
        assert not identifiers.str.contains(token, case=False, na=False).any()


def test_ops_price_range(build_outputs: dict[str, pd.DataFrame]) -> None:
    ops = build_outputs["ops"]
    assert (ops["precio_usd_kg"] >= 1.0).all()
    assert (ops["precio_usd_kg"] <= 40.0).all()


def test_pending_contracts(build_outputs: dict[str, pd.DataFrame]) -> None:
    pending = build_outputs["pending"]
    assert 5 <= len(pending) <= 10
    assert (pending["kilos"] > 0).all()
