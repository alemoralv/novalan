from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from src.run import weekly_run


def _write_yaml(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)


def _prepare_tmp_project(tmp_path: Path, monkeypatch) -> None:
    config_dir = tmp_path / "config"
    processed_dir = tmp_path / "data" / "processed"
    output_dir = tmp_path / "data" / "output"
    logs_dir = tmp_path / "logs"
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    _write_yaml(
        config_dir / "project.yaml",
        {
            "paths": {"raw_dir": "data/raw", "processed_dir": "data/processed", "output_dir": "data/output", "logs_dir": "logs"},
            "market": {"target_microns": [20, 21]},
        },
    )
    _write_yaml(config_dir / "rules.yaml", {"weights": {}, "thresholds": {"buy_score": 0.6, "wait_score": 0.3}, "coverage_target_weeks": 10})
    _write_yaml(config_dir / "backtest.yaml", {"lot_size_kg": 22000})

    monkeypatch.setattr(weekly_run, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(weekly_run, "CONFIG_DIR", config_dir)
    monkeypatch.setattr(weekly_run, "PROCESSED_DIR", processed_dir)
    monkeypatch.setattr(weekly_run, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(weekly_run, "LOGS_DIR", logs_dir)

    def fake_build_master_main() -> None:
        pd.DataFrame(
            [
                {
                    "date": "2026-02-13",
                    "mic_20_usd": 14.32,
                    "mic_21_usd": 13.75,
                    "mic_20_usd_pct_chg": 0.01,
                    "mic_21_usd_pct_chg": 0.01,
                    "emi_usd": 12.0,
                    "emi_usd_pct_chg": 0.0,
                    "audusd": 0.65,
                }
            ]
        ).to_csv(processed_dir / "master_weekly_usd.csv", index=False)
        pd.DataFrame(
            [
                {
                    "date": "2026-02-10",
                    "micron_bucket": 20,
                    "precio_usd_kg": 14.0,
                    "kilos_contrato": 22000,
                    "contrato": "C-1",
                    "proveedor": "ProvA",
                    "lead_time_days": 45,
                }
            ]
        ).to_csv(processed_dir / "ops_purchases.csv", index=False)
        pd.DataFrame(
            [
                {
                    "date": "2026-02-10",
                    "descripcion": "WOOL TOP 20 MIC",
                    "kilos": 5000,
                    "fecha_estimada_embarque": "2026-02-20",
                }
            ]
        ).to_csv(processed_dir / "pending_contracts.csv", index=False)

    def fake_build_market_features(master_csv_path: str) -> pd.DataFrame:
        _ = master_csv_path
        return pd.DataFrame(
            [
                {
                    "date": "2026-02-13",
                    "mic_20_usd": 14.32,
                    "mic_21_usd": 13.75,
                    "spread_slope_8w": -0.01,
                    "audusd_momentum": -0.02,
                }
            ]
        )

    def fake_build_ops_features(ops_csv: str, market_features_csv: str, config: dict) -> pd.DataFrame:
        _ = (ops_csv, market_features_csv, config)
        return pd.DataFrame(
            [
                {
                    "date": "2026-02-13",
                    "rolling_monthly_consumption_20": 44000,
                    "months_since_last_purchase_20": 2.2,
                    "weekly_avg_premium_20": -120,
                    "rolling_monthly_consumption_21": 28000,
                    "months_since_last_purchase_21": 0.4,
                    "weekly_avg_premium_21": 70,
                }
            ]
        )

    class FakeRulesEngine:
        def __init__(self, config: dict):
            _ = config

        def run_all(self, market_features_csv: str, ops_features_csv: str) -> pd.DataFrame:
            _ = (market_features_csv, ops_features_csv)
            return pd.DataFrame(
                [
                    {
                        "date": "2026-02-13",
                        "micron": 20,
                        "signal": "BUY",
                        "confidence_pct": 72,
                        "total_score": 0.7,
                        "key_factors_json": json.dumps(["relative_value: barato", "inventory_urgency: alta"], ensure_ascii=False),
                    },
                    {
                        "date": "2026-02-13",
                        "micron": 21,
                        "signal": "WAIT",
                        "confidence_pct": 55,
                        "total_score": 0.4,
                        "key_factors_json": json.dumps(["trend: alcista", "volatility: media-alta"], ensure_ascii=False),
                    },
                ]
            )

    monkeypatch.setattr(weekly_run, "build_master_main", fake_build_master_main)
    monkeypatch.setattr(weekly_run, "build_market_features", fake_build_market_features)
    monkeypatch.setattr(weekly_run, "build_ops_features", fake_build_ops_features)
    monkeypatch.setattr(weekly_run, "RulesEngine", FakeRulesEngine)


def test_full_pipeline(tmp_path: Path, monkeypatch) -> None:
    _prepare_tmp_project(tmp_path, monkeypatch)
    rc = weekly_run.run_weekly(dry_run=True)
    assert rc == 0


def test_dry_run_no_files(tmp_path: Path, monkeypatch) -> None:
    _prepare_tmp_project(tmp_path, monkeypatch)
    out_dir = tmp_path / "data" / "output"
    before = sorted(p.name for p in out_dir.glob("*"))
    rc = weekly_run.run_weekly(dry_run=True)
    after = sorted(p.name for p in out_dir.glob("*"))
    assert rc == 0
    assert after == before


def test_log_created(tmp_path: Path, monkeypatch) -> None:
    _prepare_tmp_project(tmp_path, monkeypatch)
    rc = weekly_run.run_weekly(dry_run=False)
    assert rc == 0
    logs = sorted((tmp_path / "logs").glob("run_*.log"))
    assert logs
    content = logs[-1].read_text(encoding="utf-8")
    for step in ["PASO 1", "PASO 2", "PASO 3", "PASO 4", "PASO 5", "PASO 6", "PASO 7", "PASO 8", "PASO 9"]:
        assert step in content
    assert "OK" in content


def test_report_schema(tmp_path: Path, monkeypatch) -> None:
    _prepare_tmp_project(tmp_path, monkeypatch)
    rc = weekly_run.run_weekly(dry_run=False)
    assert rc == 0
    reports = sorted((tmp_path / "data" / "output").glob("report_*.json"))
    assert reports
    payload = json.loads(reports[-1].read_text(encoding="utf-8"))
    required = {
        "report_date",
        "generated_at",
        "model_used",
        "executive_summary_es",
        "market_context_es",
        "signals",
        "total_recommended_kg",
        "total_estimated_cost_usd",
    }
    assert required.issubset(payload.keys())
