from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.ml.build_training_dataset import build_sft_jsonl, build_training_dataset
from src.ml.train_signal_model import train_signal_model


def test_build_training_dataset(tmp_path: Path) -> None:
    market = pd.DataFrame(
        [
            {
                "date": "2026-01-01",
                "spread_slope_8w": -0.01,
                "audusd_momentum": -0.02,
                "mic_20_ema_cross": -0.03,
                "mic_20_pctl_156w": 15.0,
                "mic_21_ema_cross": 0.02,
                "mic_21_pctl_156w": 70.0,
            },
            {
                "date": "2026-01-08",
                "spread_slope_8w": 0.00,
                "audusd_momentum": 0.01,
                "mic_20_ema_cross": -0.01,
                "mic_20_pctl_156w": 25.0,
                "mic_21_ema_cross": 0.03,
                "mic_21_pctl_156w": 80.0,
            },
        ]
    )
    ops = pd.DataFrame(
        [
            {
                "date": "2026-01-01",
                "rolling_monthly_consumption_20": 44000,
                "months_since_last_purchase_20": 2.5,
                "weekly_avg_premium_20": -100,
                "rolling_monthly_consumption_21": 26000,
                "months_since_last_purchase_21": 0.5,
                "weekly_avg_premium_21": 150,
                "avg_lead_time_days": 90,
            },
            {
                "date": "2026-01-08",
                "rolling_monthly_consumption_20": 40000,
                "months_since_last_purchase_20": 2.0,
                "weekly_avg_premium_20": -80,
                "rolling_monthly_consumption_21": 26000,
                "months_since_last_purchase_21": 0.7,
                "weekly_avg_premium_21": 120,
                "avg_lead_time_days": 92,
            },
        ]
    )
    signals = pd.DataFrame(
        [
            {"date": "2026-01-01", "micron": 20, "signal": "BUY", "confidence_pct": 70, "total_score": 0.72},
            {"date": "2026-01-01", "micron": 21, "signal": "WAIT", "confidence_pct": 40, "total_score": 0.20},
            {"date": "2026-01-08", "micron": 20, "signal": "HOLD", "confidence_pct": 55, "total_score": 0.45},
            {"date": "2026-01-08", "micron": 21, "signal": "WAIT", "confidence_pct": 42, "total_score": 0.25},
        ]
    )

    market_path = tmp_path / "market.csv"
    ops_path = tmp_path / "ops.csv"
    signals_path = tmp_path / "signals.csv"
    market.to_csv(market_path, index=False)
    ops.to_csv(ops_path, index=False)
    signals.to_csv(signals_path, index=False)

    dataset = build_training_dataset(str(market_path), str(ops_path), str(signals_path))
    assert len(dataset) == 4
    assert {"signal_label", "market_ema_cross", "ops_rolling_monthly_consumption"}.issubset(dataset.columns)

    train_jsonl, valid_jsonl = build_sft_jsonl(dataset, train_ratio=0.5)
    assert train_jsonl
    assert valid_jsonl


def test_train_signal_model(tmp_path: Path) -> None:
    rows = []
    for week in range(30):
        date = pd.Timestamp("2025-01-02") + pd.Timedelta(days=7 * week)
        for micron in [20, 21]:
            rows.append(
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "micron": micron,
                    "signal": "BUY" if week % 3 == 0 and micron == 20 else "WAIT",
                    "signal_label": 2 if week % 3 == 0 and micron == 20 else 0,
                    "confidence_pct": 70 if week % 3 == 0 and micron == 20 else 40,
                    "total_score": 0.7 if week % 3 == 0 and micron == 20 else 0.2,
                    "market_ema_cross": -0.03 if week % 3 == 0 and micron == 20 else 0.03,
                    "market_pctl_156w": 20 if week % 3 == 0 and micron == 20 else 80,
                    "ops_months_since_last_purchase": 2.5 if week % 3 == 0 and micron == 20 else 0.4,
                    "ops_weekly_avg_premium": -120 if week % 3 == 0 and micron == 20 else 140,
                }
            )
    dataset = pd.DataFrame(rows)
    dataset_path = tmp_path / "ml_dataset.csv"
    dataset.to_csv(dataset_path, index=False)

    result = train_signal_model(dataset_path=dataset_path)
    assert result.model_path.exists()
    assert result.metrics_path.exists()
    assert 0.0 <= result.metrics["accuracy"] <= 1.0

