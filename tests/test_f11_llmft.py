from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.run import weekly_run
from src.signal import llmft_engine
from src.signal.llmft_engine import LLMFTSignalEngine


def _write_yaml(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)


def _toy_market_ops(tmp_path: Path) -> tuple[str, str]:
    market = pd.DataFrame(
        [
            {
                "date": "2026-02-06",
                "mic_20_pctl_156w": 22.0,
                "mic_21_pctl_156w": 78.0,
                "mic_20_ema_cross": -0.02,
                "mic_21_ema_cross": 0.03,
                "spread_slope_8w": -0.01,
                "audusd_momentum": -0.02,
            }
        ]
    )
    ops = pd.DataFrame(
        [
            {
                "date": "2026-02-06",
                "rolling_monthly_consumption_20": 40000,
                "months_since_last_purchase_20": 2.3,
                "weekly_avg_premium_20": -80,
                "rolling_monthly_consumption_21": 25000,
                "months_since_last_purchase_21": 0.6,
                "weekly_avg_premium_21": 120,
            }
        ]
    )
    market_path = tmp_path / "market_features.csv"
    ops_path = tmp_path / "ops_features.csv"
    market.to_csv(market_path, index=False)
    ops.to_csv(ops_path, index=False)
    return str(market_path), str(ops_path)


def _toy_market_ops_two_weeks(tmp_path: Path) -> tuple[str, str]:
    market = pd.DataFrame(
        [
            {
                "date": "2026-02-06",
                "mic_20_pctl_156w": 22.0,
                "mic_21_pctl_156w": 78.0,
                "mic_20_ema_cross": -0.02,
                "mic_21_ema_cross": 0.03,
                "spread_slope_8w": -0.01,
                "audusd_momentum": -0.02,
            },
            {
                "date": "2026-02-13",
                "mic_20_pctl_156w": 25.0,
                "mic_21_pctl_156w": 70.0,
                "mic_20_ema_cross": -0.01,
                "mic_21_ema_cross": 0.02,
                "spread_slope_8w": 0.0,
                "audusd_momentum": -0.01,
            },
        ]
    )
    ops = pd.DataFrame(
        [
            {
                "date": "2026-02-06",
                "rolling_monthly_consumption_20": 40000,
                "months_since_last_purchase_20": 2.3,
                "weekly_avg_premium_20": -80,
                "rolling_monthly_consumption_21": 25000,
                "months_since_last_purchase_21": 0.6,
                "weekly_avg_premium_21": 120,
            },
            {
                "date": "2026-02-13",
                "rolling_monthly_consumption_20": 41000,
                "months_since_last_purchase_20": 2.1,
                "weekly_avg_premium_20": -60,
                "rolling_monthly_consumption_21": 26000,
                "months_since_last_purchase_21": 0.8,
                "weekly_avg_premium_21": 110,
            },
        ]
    )
    market_path = tmp_path / "market_features_2w.csv"
    ops_path = tmp_path / "ops_features_2w.csv"
    market.to_csv(market_path, index=False)
    ops.to_csv(ops_path, index=False)
    return str(market_path), str(ops_path)


def _rules_cfg() -> dict:
    return {
        "weights": {
            "trend": 0.20,
            "volatility": 0.15,
            "relative_value": 0.20,
            "quality_spread": 0.10,
            "fx": 0.10,
            "inventory_urgency": 0.15,
            "supplier_premium": 0.10,
        },
        "thresholds": {"buy_score": 0.6, "wait_score": 0.3},
    }


def test_llmft_output_schema(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    market_path, ops_path = _toy_market_ops(tmp_path)

    def fake_predict(features_dict: dict) -> dict:
        _ = features_dict
        return {"signal": "BUY", "confidence_pct": 83, "total_score": 0.81, "key_factors_json": ["rv barato", "fx favorable"]}

    monkeypatch.setattr(llmft_engine, "predict_signal", fake_predict)
    engine = LLMFTSignalEngine(rules_config=_rules_cfg())
    df = engine.run_all(market_path, ops_path)

    required = {"date", "micron", "signal", "confidence_pct", "total_score", "key_factors_json"}
    assert required.issubset(df.columns)
    assert not df.empty
    assert df["signal"].isin(["BUY", "HOLD", "WAIT"]).all()
    assert pd.to_numeric(df["confidence_pct"], errors="coerce").between(30, 95).all()
    assert pd.to_numeric(df["total_score"], errors="coerce").between(0.0, 1.0).all()
    assert df["key_factors_json"].map(lambda x: isinstance(json.loads(x), list)).all()


def test_llmft_invalid_json_fallback_ml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    market_path, ops_path = _toy_market_ops(tmp_path)

    def broken_predict(_features_dict: dict) -> dict:
        raise ValueError("json invalido")

    monkeypatch.setattr(llmft_engine, "predict_signal", broken_predict)
    engine = LLMFTSignalEngine(rules_config=_rules_cfg())
    monkeypatch.setattr(
        engine,
        "_predict_with_ml_fallback",
        lambda market_row, ops_row, micron: {
            "signal": "HOLD",
            "confidence_pct": 60,
            "total_score": 0.52,
            "key_factors_json": ["fallback_ml"],
        },
    )
    df = engine.run_all(market_path, ops_path)
    assert not df.empty
    assert (df["signal"] == "HOLD").all()
    assert int(engine.last_stats["fallback_ml"]) > 0


def test_llmft_timeout_fallback_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    market_path, ops_path = _toy_market_ops(tmp_path)

    def timeout_predict(_features_dict: dict) -> dict:
        raise TimeoutError("timeout")

    monkeypatch.setattr(llmft_engine, "predict_signal", timeout_predict)
    engine = LLMFTSignalEngine(rules_config=_rules_cfg())
    monkeypatch.setattr(engine, "_predict_with_ml_fallback", lambda market_row, ops_row, micron: (_ for _ in ()).throw(RuntimeError("ml fail")))
    df = engine.run_all(market_path, ops_path)

    assert not df.empty
    assert int(engine.last_stats["fallback_rules"]) > 0
    assert df["signal"].isin(["BUY", "HOLD", "WAIT"]).all()


def test_circuit_breaker_opens_after_threshold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    market_path, ops_path = _toy_market_ops_two_weeks(tmp_path)
    monkeypatch.setenv("WOOL_LLMFT_CB_ENABLED", "true")
    monkeypatch.setenv("WOOL_LLMFT_CB_FAIL_THRESHOLD", "2")
    monkeypatch.setenv("WOOL_LLMFT_CB_COOLDOWN_SEC", "60")
    calls = {"n": 0}

    def always_fail(_features_dict: dict) -> dict:
        calls["n"] += 1
        raise TimeoutError("provider down")

    monkeypatch.setattr(llmft_engine, "predict_signal", always_fail)
    engine = LLMFTSignalEngine(rules_config=_rules_cfg())
    monkeypatch.setattr(
        engine,
        "_predict_with_ml_fallback",
        lambda market_row, ops_row, micron: {
            "signal": "HOLD",
            "confidence_pct": 62,
            "total_score": 0.5,
            "key_factors_json": ["fallback_ml"],
        },
    )
    df = engine.run_all(market_path, ops_path)

    assert len(df) == 4
    assert calls["n"] == 2
    assert int(engine.last_stats["circuit_breaker_open_events"]) == 1
    assert int(engine.last_stats["circuit_breaker_skipped_calls"]) == 2
    assert int(engine.last_stats["consecutive_failures_max"]) >= 2


def test_circuit_breaker_open_skips_provider_calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    market_path, ops_path = _toy_market_ops_two_weeks(tmp_path)
    monkeypatch.setenv("WOOL_LLMFT_CB_ENABLED", "true")
    monkeypatch.setenv("WOOL_LLMFT_CB_FAIL_THRESHOLD", "1")
    monkeypatch.setenv("WOOL_LLMFT_CB_COOLDOWN_SEC", "60")
    calls = {"n": 0}

    def always_fail(_features_dict: dict) -> dict:
        calls["n"] += 1
        raise TimeoutError("provider down")

    monkeypatch.setattr(llmft_engine, "predict_signal", always_fail)
    engine = LLMFTSignalEngine(rules_config=_rules_cfg())
    monkeypatch.setattr(
        engine,
        "_predict_with_ml_fallback",
        lambda market_row, ops_row, micron: {
            "signal": "HOLD",
            "confidence_pct": 61,
            "total_score": 0.49,
            "key_factors_json": ["fallback_ml"],
        },
    )
    _ = engine.run_all(market_path, ops_path)

    assert calls["n"] == 1
    assert int(engine.last_stats["circuit_breaker_skipped_calls"]) == 3


def test_circuit_breaker_retries_after_cooldown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    market_path, ops_path = _toy_market_ops_two_weeks(tmp_path)
    monkeypatch.setenv("WOOL_LLMFT_CB_ENABLED", "true")
    monkeypatch.setenv("WOOL_LLMFT_CB_FAIL_THRESHOLD", "1")
    monkeypatch.setenv("WOOL_LLMFT_CB_COOLDOWN_SEC", "1")
    calls = {"n": 0}

    def always_fail(_features_dict: dict) -> dict:
        calls["n"] += 1
        raise TimeoutError("provider down")

    monkeypatch.setattr(llmft_engine, "predict_signal", always_fail)
    engine = LLMFTSignalEngine(rules_config=_rules_cfg())
    monkeypatch.setattr(
        engine,
        "_predict_with_ml_fallback",
        lambda market_row, ops_row, micron: {
            "signal": "HOLD",
            "confidence_pct": 64,
            "total_score": 0.53,
            "key_factors_json": ["fallback_ml"],
        },
    )
    ticks = iter([0.0, 0.0, 0.2, 1.3, 1.3, 1.4])
    monkeypatch.setattr(engine, "_now", lambda: next(ticks, 1.4))
    _ = engine.run_all(market_path, ops_path)

    assert calls["n"] == 2
    assert int(engine.last_stats["circuit_breaker_open_events"]) == 2
    assert int(engine.last_stats["circuit_breaker_skipped_calls"]) == 2


def test_weekly_run_llmft_dry_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    config_dir = tmp_path / "config"
    processed_dir = tmp_path / "data" / "processed"
    output_dir = tmp_path / "data" / "output"
    logs_dir = tmp_path / "logs"
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    _write_yaml(config_dir / "project.yaml", {"paths": {}, "market": {"target_microns": [20, 21]}})
    _write_yaml(config_dir / "rules.yaml", {**_rules_cfg(), "coverage_target_weeks": 10})
    _write_yaml(config_dir / "backtest.yaml", {"lot_size_kg": 22000})

    monkeypatch.setattr(weekly_run, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(weekly_run, "CONFIG_DIR", config_dir)
    monkeypatch.setattr(weekly_run, "PROCESSED_DIR", processed_dir)
    monkeypatch.setattr(weekly_run, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(weekly_run, "LOGS_DIR", logs_dir)

    def fake_build_master_main() -> None:
        pd.DataFrame(
            [{"date": "2026-02-06", "mic_20_usd": 14.0, "mic_21_usd": 13.5, "emi_usd": 12.1, "audusd": 0.65}]
        ).to_csv(processed_dir / "master_weekly_usd.csv", index=False)
        pd.DataFrame(
            [
                {
                    "date": "2026-02-01",
                    "micron_bucket": 20,
                    "precio_usd_kg": 14.0,
                    "kilos_contrato": 22000,
                    "contrato": "C-1",
                    "proveedor": "ProvA",
                    "lead_time_days": 40,
                }
            ]
        ).to_csv(processed_dir / "ops_purchases.csv", index=False)
        pd.DataFrame(
            [{"date": "2026-02-01", "descripcion": "WOOL TOP 20 MIC", "kilos": 3000, "fecha_estimada_embarque": "2026-02-20"}]
        ).to_csv(processed_dir / "pending_contracts.csv", index=False)

    def fake_market(_master_csv_path: str) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "date": "2026-02-06",
                    "mic_20_pctl_156w": 25.0,
                    "mic_21_pctl_156w": 72.0,
                    "mic_20_ema_cross": -0.02,
                    "mic_21_ema_cross": 0.01,
                    "spread_slope_8w": -0.01,
                    "audusd_momentum": -0.02,
                }
            ]
        )

    def fake_ops(_ops_csv: str, _market_csv: str, _cfg: dict) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "date": "2026-02-06",
                    "rolling_monthly_consumption_20": 42000,
                    "months_since_last_purchase_20": 2.0,
                    "weekly_avg_premium_20": -100,
                    "rolling_monthly_consumption_21": 26000,
                    "months_since_last_purchase_21": 0.5,
                    "weekly_avg_premium_21": 100,
                }
            ]
        )

    class FakeLLMFTEngine:
        def __init__(self, rules_config: dict | None = None):
            _ = rules_config
            self.last_stats = {
                "total_predictions": 2,
                "llmft_direct": 1,
                "fallback_ml": 1,
                "fallback_rules": 0,
                "avg_latency_ms": 120.0,
                "coverage_no_fallback_pct": 50.0,
                "circuit_breaker_open_events": 1,
                "circuit_breaker_skipped_calls": 1,
                "consecutive_failures_max": 3,
            }

        def run_all(self, market_features_csv: str, ops_features_csv: str) -> pd.DataFrame:
            _ = (market_features_csv, ops_features_csv)
            return pd.DataFrame(
                [
                    {
                        "date": "2026-02-06",
                        "micron": 20,
                        "signal": "BUY",
                        "confidence_pct": 80,
                        "total_score": 0.8,
                        "key_factors_json": json.dumps(["llmft ok"]),
                    },
                    {
                        "date": "2026-02-06",
                        "micron": 21,
                        "signal": "HOLD",
                        "confidence_pct": 60,
                        "total_score": 0.55,
                        "key_factors_json": json.dumps(["fallback ml"]),
                    },
                ]
            )

    monkeypatch.setattr(weekly_run, "build_master_main", fake_build_master_main)
    monkeypatch.setattr(weekly_run, "build_market_features", fake_market)
    monkeypatch.setattr(weekly_run, "build_ops_features", fake_ops)
    monkeypatch.setattr(weekly_run, "LLMFTSignalEngine", FakeLLMFTEngine)

    rc = weekly_run.run_weekly(decision_backend="llmft", dry_run=True)
    std = capsys.readouterr().out
    assert rc == 0
    assert "LLMFT cobertura y fallback" in std
    assert "cb_state: OPENED" in std
    assert "cb_skipped_calls: 1" in std


def test_signal_domain_constraints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    market_path, ops_path = _toy_market_ops(tmp_path)
    monkeypatch.setattr(
        llmft_engine,
        "predict_signal",
        lambda _features_dict: {
            "signal": "buy",
            "confidence_pct": 999,
            "total_score": -3.0,
            "key_factors_json": '["x"]',
        },
    )
    engine = LLMFTSignalEngine(rules_config=_rules_cfg())
    df = engine.run_all(market_path, ops_path)
    assert df["signal"].isin(["BUY", "HOLD", "WAIT"]).all()
    assert pd.to_numeric(df["confidence_pct"], errors="coerce").between(30, 95).all()
    assert pd.to_numeric(df["total_score"], errors="coerce").between(0.0, 1.0).all()
