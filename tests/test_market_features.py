from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pandas.testing as pdt
import pytest

from src.features.build_market_features import build_market_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MASTER_PATH = PROCESSED_DIR / "master_weekly_usd.csv"


@pytest.fixture(scope="module")
def market_df() -> pd.DataFrame:
    result = subprocess.run(
        [sys.executable, "-m", "src.features.build_market_features"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert (
        result.returncode == 0
    ), f"build_market_features fallo:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    return pd.read_csv(PROCESSED_DIR / "market_features.csv", parse_dates=["date"])


def _build_synthetic_master(prices: list[float], output_path: Path) -> pd.DataFrame:
    dates = pd.date_range("2024-01-05", periods=len(prices), freq="W-FRI")
    frame = pd.DataFrame(
        {
            "date": dates,
            "audusd": [0.70] * len(prices),
            "emi_aud": [1300] * len(prices),
            "emi_usd": prices,
        }
    )

    for micron in [17, 18, 19, 20, 21, 22, 23]:
        usd_col = f"mic_{micron}_usd"
        aud_col = f"mic_{micron}_aud"
        frame[usd_col] = prices
        frame[aud_col] = frame[usd_col] / frame["audusd"]

    for micron in [17, 18, 19, 20, 21, 22, 23]:
        usd_col = f"mic_{micron}_usd"
        frame[f"{usd_col}_pct_chg"] = frame[usd_col].pct_change(fill_method=None)

    frame["emi_usd_pct_chg"] = frame["emi_usd"].pct_change(fill_method=None)
    frame.to_csv(output_path, index=False, date_format="%Y-%m-%d")
    return frame


def test_no_future_leakage(tmp_path: Path) -> None:
    temp_master = tmp_path / "master_weekly_usd.csv"
    original = pd.read_csv(MASTER_PATH)
    original.to_csv(temp_master, index=False)

    base_features = build_market_features(str(temp_master))
    row_minus_2 = base_features.iloc[-2].copy()

    modified = pd.read_csv(temp_master)
    modified.loc[modified.index[-1], "mic_20_usd"] = modified.loc[modified.index[-1], "mic_20_usd"] + 100.0
    modified.to_csv(temp_master, index=False)

    new_features = build_market_features(str(temp_master))
    pdt.assert_series_equal(row_minus_2, new_features.iloc[-2], check_names=False)


def test_ema_cross_sign(tmp_path: Path) -> None:
    up_master = tmp_path / "master_up.csv"
    _build_synthetic_master(prices=[float(i) for i in range(1, 21)], output_path=up_master)
    up_features = build_market_features(str(up_master))
    assert up_features["mic_20_ema_cross"].iloc[-1] > 0

    down_master = tmp_path / "master_down.csv"
    _build_synthetic_master(prices=[float(i) for i in range(20, 0, -1)], output_path=down_master)
    down_features = build_market_features(str(down_master))
    assert down_features["mic_20_ema_cross"].iloc[-1] < 0


def test_nan_warmup(market_df: pd.DataFrame) -> None:
    warmup_cols = [
        "mic_20_ema_12w",
        "mic_20_slope_4w",
        "mic_20_accel_4w",
        "mic_20_vol_8w",
        "mic_20_range_8w",
    ]
    assert market_df.loc[:10, warmup_cols].isna().any(axis=1).all()

    row_20_trend_vol = [
        "mic_20_ema_4w",
        "mic_20_ema_12w",
        "mic_20_ema_cross",
        "mic_20_slope_4w",
        "mic_20_accel_4w",
        "mic_20_vol_8w",
        "mic_20_range_8w",
        "mic_20_shock_flag",
    ]
    assert market_df.loc[20, row_20_trend_vol].notna().all()


def test_output_shape(market_df: pd.DataFrame) -> None:
    master = pd.read_csv(MASTER_PATH, parse_dates=["date"])
    assert len(market_df) == len(master)
    assert market_df.shape[1] > master.shape[1]

    expected_cols = [
        "mic_20_ema_4w",
        "mic_20_vol_8w",
        "spread_fine_coarse",
        "spread_slope_8w",
        "audusd_ema_12w",
    ]
    for col in expected_cols:
        assert col in market_df.columns


def test_shock_flag_binary(market_df: pd.DataFrame) -> None:
    prefixes = [f"mic_{m}" for m in [17, 18, 19, 20, 21, 22, 23]] + ["emi_usd"]
    for prefix in prefixes:
        col = f"{prefix}_shock_flag"
        values = market_df[col].dropna().unique().tolist()
        assert set(values).issubset({0, 1}), f"{col} contiene valores no binarios: {values}"


def test_percentile_range(market_df: pd.DataFrame) -> None:
    prefixes = [f"mic_{m}" for m in [17, 18, 19, 20, 21, 22, 23]] + ["emi_usd"]
    for prefix in prefixes:
        col = f"{prefix}_pctl_156w"
        series = market_df[col].dropna()
        assert ((series >= 0.0) & (series <= 100.0)).all(), f"{col} fuera de [0, 100]"
