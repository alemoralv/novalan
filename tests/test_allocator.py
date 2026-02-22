from __future__ import annotations

import pandas as pd

from src.signal.allocator import Allocator


def _base_allocator() -> Allocator:
    return Allocator({"coverage_target_weeks": 10, "lot_size_kg": 22000})


def _base_market_row() -> pd.Series:
    return pd.Series({"date": "2026-02-13", "mic_20_usd": 14.32, "mic_21_usd": 13.75})


def _empty_pending() -> pd.DataFrame:
    return pd.DataFrame(columns=["date", "lote_interno", "contrato", "descripcion", "kilos", "fecha_estimada_embarque"])


def test_urgency_priority() -> None:
    allocator = _base_allocator()
    signals = [
        {"micron": 20, "signal": "BUY", "total_score": 0.65},
        {"micron": 21, "signal": "BUY", "total_score": 0.65},
    ]
    ops_row = pd.Series(
        {
            "rolling_monthly_consumption_20": 44000.0,
            "months_since_last_purchase_20": 0.8,
            "rolling_monthly_consumption_21": 8000.0,
            "months_since_last_purchase_21": 0.1,
        }
    )

    result = allocator.allocate(signals, ops_row, _empty_pending(), _base_market_row())
    by_micron = {row["micron"]: row for row in result["allocations"]}
    assert by_micron[20]["coverage_current_weeks"] < 4.0
    assert by_micron[21]["coverage_current_weeks"] > 10.0
    assert by_micron[20]["priority"] > by_micron[21]["priority"]


def test_lot_rounding() -> None:
    allocator = _base_allocator()
    signals = [
        {"micron": 20, "signal": "BUY", "total_score": 0.7},
        {"micron": 21, "signal": "BUY", "total_score": 0.4},
        {"micron": 22, "signal": "HOLD", "total_score": 0.5},
    ]
    ops_row = pd.Series(
        {
            "rolling_monthly_consumption_20": 25000.0,
            "months_since_last_purchase_20": 3.5,
            "rolling_monthly_consumption_21": 16000.0,
            "months_since_last_purchase_21": 2.2,
            "rolling_monthly_consumption_22": 10000.0,
            "months_since_last_purchase_22": 0.2,
        }
    )
    market_row = pd.Series({"date": "2026-02-13", "mic_20_usd": 14.0, "mic_21_usd": 13.0, "mic_22_usd": 12.5})

    result = allocator.allocate(signals, ops_row, _empty_pending(), market_row)
    for row in result["allocations"]:
        assert row["recommended_kg"] % 22000 == 0


def test_no_buy_if_covered() -> None:
    allocator = _base_allocator()
    signals = [
        {"micron": 20, "signal": "BUY", "total_score": 0.9},
        {"micron": 21, "signal": "BUY", "total_score": 0.8},
    ]
    ops_row = pd.Series(
        {
            "rolling_monthly_consumption_20": 6000.0,
            "months_since_last_purchase_20": 0.1,
            "rolling_monthly_consumption_21": 6500.0,
            "months_since_last_purchase_21": 0.2,
        }
    )

    result = allocator.allocate(signals, ops_row, _empty_pending(), _base_market_row())
    assert result["total_recommended_kg"] == 0


def test_pending_reduces_gap() -> None:
    allocator = _base_allocator()
    signals = [{"micron": 20, "signal": "BUY", "total_score": 0.7}]
    ops_row = pd.Series({"rolling_monthly_consumption_20": 24000.0, "months_since_last_purchase_20": 3.2})
    market_row = _base_market_row()

    no_pending = allocator.allocate(signals, ops_row, _empty_pending(), market_row)
    with_pending_df = pd.DataFrame(
        [
            {
                "date": "2026-02-10",
                "lote_interno": "L-1",
                "contrato": "C-1",
                "descripcion": "PATAGONIA WOOL TOP 20 MIC",
                "kilos": 22000.0,
                "fecha_estimada_embarque": "",
            }
        ]
    )
    with_pending = allocator.allocate(signals, ops_row, with_pending_df, market_row)

    row_no_pending = no_pending["allocations"][0]
    row_with_pending = with_pending["allocations"][0]

    assert row_with_pending["coverage_after_purchase_weeks"] >= row_no_pending["coverage_after_purchase_weeks"]
    assert row_with_pending["recommended_kg"] <= row_no_pending["recommended_kg"]
