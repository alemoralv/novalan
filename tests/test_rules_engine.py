from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pandas.testing as pdt
import pytest
import yaml

from src.signal.rules_engine import RulesEngine


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RULES_CONFIG_PATH = PROJECT_ROOT / "config" / "rules.yaml"


@pytest.fixture(scope="module")
def rules_config() -> dict:
    with RULES_CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


@pytest.fixture(scope="module")
def run_signals() -> pd.DataFrame:
    result = subprocess.run(
        [sys.executable, "-m", "src.signal.rules_engine"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"rules_engine fallo:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    return pd.read_csv(PROCESSED_DIR / "signals.csv", parse_dates=["date"])


def _renormalize_weights(weights: dict[str, float], key: str, target_weight: float) -> dict[str, float]:
    out = dict(weights)
    remaining = 1.0 - target_weight
    base_remaining = 1.0 - out[key]
    for name, value in list(out.items()):
        if name == key:
            out[name] = target_weight
        else:
            out[name] = value * remaining / base_remaining
    return out


def test_deterministic(rules_config: dict) -> None:
    engine = RulesEngine(rules_config)
    first = engine.run_all(str(PROCESSED_DIR / "market_features.csv"), str(PROCESSED_DIR / "ops_features.csv"))
    second = engine.run_all(str(PROCESSED_DIR / "market_features.csv"), str(PROCESSED_DIR / "ops_features.csv"))
    pdt.assert_frame_equal(first, second)


def test_extreme_buy(rules_config: dict) -> None:
    engine = RulesEngine(rules_config)
    market_row = pd.Series(
        {
            "date": "2026-02-13",
            "mic_20_ema_cross": -0.05,
            "mic_20_accel_4w": -0.01,
            "mic_20_vol_8w_pctl": 20.0,
            "mic_20_shock_flag": 0,
            "mic_20_pctl_156w": 10.0,
            "spread_slope_8w": 0.0,
            "audusd_momentum": -0.04,
        }
    )
    ops_row = pd.Series(
        {
            "rolling_monthly_consumption_20": 15000.0,
            "months_since_last_purchase_20": 4.0,
            "weekly_avg_premium_20": -250.0,
        }
    )
    result = engine.score_week(market_row=market_row, ops_row=ops_row, micron=20)
    assert result["signal"] == "BUY"
    assert result["confidence_pct"] >= 70


def test_extreme_wait(rules_config: dict) -> None:
    engine = RulesEngine(rules_config)
    market_row = pd.Series(
        {
            "date": "2026-02-13",
            "mic_20_ema_cross": 0.08,
            "mic_20_accel_4w": 0.02,
            "mic_20_vol_8w_pctl": 90.0,
            "mic_20_shock_flag": 0,
            "mic_20_pctl_156w": 90.0,
            "spread_slope_8w": 0.02,
            "audusd_momentum": 0.05,
        }
    )
    ops_row = pd.Series(
        {
            "rolling_monthly_consumption_20": 15000.0,
            "months_since_last_purchase_20": 0.5,
            "weekly_avg_premium_20": 350.0,
        }
    )
    result = engine.score_week(market_row=market_row, ops_row=ops_row, micron=20)
    assert result["signal"] == "WAIT"


def test_weight_sensitivity(rules_config: dict) -> None:
    base_engine = RulesEngine(rules_config)
    market_row = pd.Series(
        {
            "date": "2026-02-13",
            "mic_20_ema_cross": -0.01,
            "mic_20_accel_4w": -0.005,
            "mic_20_vol_8w_pctl": 40.0,
            "mic_20_shock_flag": 0,
            "mic_20_pctl_156w": 35.0,
            "spread_slope_8w": -0.01,
            "audusd_momentum": -0.01,
        }
    )
    ops_row = pd.Series(
        {
            "rolling_monthly_consumption_20": 12000.0,
            "months_since_last_purchase_20": 2.2,
            "weekly_avg_premium_20": 50.0,
        }
    )
    base_score = base_engine.score_week(market_row=market_row, ops_row=ops_row, micron=20)["total_score"]

    modified_config = {
        **rules_config,
        "weights": _renormalize_weights(rules_config["weights"], "relative_value", 0.50),
    }
    modified_engine = RulesEngine(modified_config)
    new_score = modified_engine.score_week(market_row=market_row, ops_row=ops_row, micron=20)["total_score"]
    assert new_score != base_score


def test_all_microns_scored(run_signals: pd.DataFrame) -> None:
    counts = run_signals.groupby("date")["micron"].nunique()
    assert (counts == 7).all()


def test_scores_in_range(run_signals: pd.DataFrame) -> None:
    score_cols = [
        "trend_score",
        "volatility_score",
        "relative_value_score",
        "quality_spread_score",
        "fx_score",
        "inventory_urgency_score",
        "supplier_premium_score",
        "total_score",
    ]
    for col in score_cols:
        values = pd.to_numeric(run_signals[col], errors="coerce").dropna()
        assert ((values >= 0.0) & (values <= 1.0)).all(), f"{col} fuera de [0,1]"

    conf = pd.to_numeric(run_signals["confidence_pct"], errors="coerce").dropna()
    assert ((conf >= 30) & (conf <= 95)).all()
