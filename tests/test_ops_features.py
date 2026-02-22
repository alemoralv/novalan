from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


@pytest.fixture(scope="module")
def ops_outputs() -> dict[str, pd.DataFrame]:
    result = subprocess.run(
        [sys.executable, "-m", "src.features.build_ops_features"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert (
        result.returncode == 0
    ), f"build_ops_features fallo:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"

    purchase_analysis = pd.read_csv(PROCESSED_DIR / "purchase_analysis.csv", parse_dates=["date", "market_date"])
    ops_features = pd.read_csv(PROCESSED_DIR / "ops_features.csv", parse_dates=["date"])
    market_features = pd.read_csv(PROCESSED_DIR / "market_features.csv", parse_dates=["date"])
    ops_purchases = pd.read_csv(PROCESSED_DIR / "ops_purchases.csv", parse_dates=["date"])
    return {
        "purchase_analysis": purchase_analysis,
        "ops_features": ops_features,
        "market_features": market_features,
        "ops_purchases": ops_purchases,
    }


def test_premium_range(ops_outputs: dict[str, pd.DataFrame]) -> None:
    purchase_analysis = ops_outputs["purchase_analysis"]
    premium = pd.to_numeric(purchase_analysis["premium_bps"], errors="coerce").dropna()
    assert len(premium) > 0
    in_range_ratio = ((premium >= -1500) & (premium <= 1500)).mean()
    assert in_range_ratio >= 0.90


def test_alignment(ops_outputs: dict[str, pd.DataFrame]) -> None:
    ops_dates = ops_outputs["ops_features"]["date"].tolist()
    market_dates = ops_outputs["market_features"]["date"].tolist()
    assert ops_dates == market_dates


def test_no_future_purchases(ops_outputs: dict[str, pd.DataFrame]) -> None:
    ops_features = ops_outputs["ops_features"]
    ops_purchases = ops_outputs["ops_purchases"].copy()
    market_dates = ops_outputs["market_features"][["date"]].sort_values("date")
    mic = 20

    t = ops_features["date"].sort_values().iloc[len(ops_features) // 2]
    prev_dates = ops_features.loc[ops_features["date"] < t, "date"]
    prev_t = prev_dates.max() if not prev_dates.empty else pd.Timestamp.min

    purchases_mic = ops_purchases[pd.to_numeric(ops_purchases["micron_bucket"], errors="coerce") == mic].copy()
    purchases_mic = purchases_mic.sort_values("date")

    mapped = pd.merge_asof(
        purchases_mic,
        market_dates.rename(columns={"date": "feature_week_date"}),
        left_on="date",
        right_on="feature_week_date",
        direction="forward",
    )
    mapped_week = mapped[mapped["feature_week_date"] == t]
    assert (mapped_week["date"] <= t).all()
    assert (mapped_week["date"] > prev_t).all()

    expected_kg = float(pd.to_numeric(mapped_week["kilos_contrato"], errors="coerce").fillna(0.0).sum())
    reported_kg = float(ops_features.loc[ops_features["date"] == t, f"weekly_kg_{mic}"].iloc[0])
    assert reported_kg == pytest.approx(expected_kg, rel=1e-9, abs=1e-9)


def test_hhi_range(ops_outputs: dict[str, pd.DataFrame]) -> None:
    series = pd.to_numeric(ops_outputs["ops_features"]["herfindahl_supplier"], errors="coerce")
    valid = series.dropna()
    assert ((valid >= 0.0) & (valid <= 1.0)).all()


def test_zero_weeks(ops_outputs: dict[str, pd.DataFrame]) -> None:
    ops_features = ops_outputs["ops_features"]
    kg_cols = [col for col in ops_features.columns if col.startswith("weekly_kg_")]
    purchases_cols = [col for col in ops_features.columns if col.startswith("weekly_purchases_")]

    for kg_col, purchases_col in zip(sorted(kg_cols), sorted(purchases_cols), strict=False):
        zero_weeks = ops_features[kg_col] == 0
        assert (ops_features.loc[zero_weeks, purchases_col] == 0).all()
