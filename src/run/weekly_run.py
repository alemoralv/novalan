"""
Orquestador semanal end-to-end de WoolAdvisor.
"""

from __future__ import annotations

import argparse
import json
import os
import traceback
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import pandas as pd
import yaml

from src.eval.backtest import BacktestSimulator
from src.features.build_market_features import build_market_features
from src.features.build_ops_features import build_ops_features
from src.ingest.build_master import main as build_master_main
from src.ml.build_training_dataset import build_sft_jsonl, build_training_dataset
from src.ml.train_signal_model import train_signal_model
from src.report.narrator import narrate
from src.signal.allocator import Allocator
from src.signal.llmft_engine import LLMFTSignalEngine
from src.signal.ml_engine import MLSignalEngine
from src.signal.rules_engine import RulesEngine


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "data" / "output"
LOGS_DIR = PROJECT_ROOT / "logs"
DEBUG_LOG_PATH = PROJECT_ROOT / ".cursor" / "debug.log"


def _debug_log(run_id: str, hypothesis_id: str, location: str, message: str, data: dict[str, Any]) -> None:
    payload = {
        "id": f"{run_id}:{hypothesis_id}:{int(datetime.now(UTC).timestamp() * 1000)}",
        "timestamp": int(datetime.now(UTC).timestamp() * 1000),
        "runId": run_id,
        "hypothesisId": hypothesis_id,
        "location": location,
        "message": message,
        "data": data,
    }
    try:
        DEBUG_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with DEBUG_LOG_PATH.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _load_env_file(env_path: Path | None = None) -> None:
    path = env_path or (PROJECT_ROOT / ".env")
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue

        value = value.strip()
        if len(value) >= 2 and ((value[0] == '"' and value[-1] == '"') or (value[0] == "'" and value[-1] == "'")):
            value = value[1:-1]
        os.environ.setdefault(key, value)


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


class RunLogger:
    def __init__(self, dry_run: bool, report_date: str):
        self.dry_run = dry_run
        self.log_path = LOGS_DIR / f"run_{report_date}.log"
        if not dry_run:
            LOGS_DIR.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _stamp() -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def log(self, message: str) -> None:
        line = f"[{self._stamp()}] {message}"
        print(line)
        if not self.dry_run:
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")


def _parse_key_factors(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(v) for v in parsed]
        except json.JSONDecodeError:
            pass
        return [text]
    return []


def _pick_signal_date(signals_df: pd.DataFrame, date_arg: str | None) -> pd.Timestamp:
    if signals_df.empty:
        raise ValueError("signals_df vacio, no hay fecha para ejecutar.")
    all_dates = sorted(pd.to_datetime(signals_df["date"], errors="coerce").dropna().unique())
    if not all_dates:
        raise ValueError("signals_df sin fechas validas.")
    if date_arg is None:
        return pd.Timestamp(all_dates[-1])
    wanted = pd.to_datetime(date_arg, errors="coerce")
    if pd.isna(wanted):
        raise ValueError(f"--date invalida: {date_arg}")
    if wanted not in all_dates:
        available = ", ".join(pd.Timestamp(x).strftime("%Y-%m-%d") for x in all_dates[-6:])
        raise ValueError(f"Fecha {wanted.strftime('%Y-%m-%d')} no encontrada en signals.csv. Ultimas disponibles: {available}")
    return pd.Timestamp(wanted)


def _latest_row_on_or_before(df: pd.DataFrame, date_col: str, target_date: pd.Timestamp) -> pd.Series:
    tmp = df.copy()
    tmp[date_col] = pd.to_datetime(tmp[date_col], errors="coerce")
    scoped = tmp[tmp[date_col] <= target_date].sort_values(date_col)
    if scoped.empty:
        raise ValueError(f"No hay fila en {date_col} <= {target_date.date()}")
    return scoped.iloc[-1]


def _safe_round(value: Any, digits: int = 4) -> float | None:
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(numeric):
        return None
    return round(float(numeric), digits)


def _safe_int(value: Any) -> int | None:
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(numeric):
        return None
    return int(round(float(numeric)))


def _date_span(df: pd.DataFrame, date_col: str) -> dict[str, Any]:
    if df.empty or date_col not in df.columns:
        return {"rows": int(len(df)), "start": None, "end": None}
    parsed = pd.to_datetime(df[date_col], errors="coerce").dropna().sort_values()
    if parsed.empty:
        return {"rows": int(len(df)), "start": None, "end": None}
    return {
        "rows": int(len(df)),
        "start": parsed.iloc[0].strftime("%Y-%m-%d"),
        "end": parsed.iloc[-1].strftime("%Y-%m-%d"),
    }


def _build_analysis_context(
    target_date: pd.Timestamp,
    signals_df: pd.DataFrame,
    week_signals_df: pd.DataFrame,
    allocation_result: dict[str, Any],
    market_df: pd.DataFrame,
    ops_df: pd.DataFrame,
    market_row: pd.Series,
    ops_row: pd.Series,
    pending_df: pd.DataFrame,
    backtest_results: dict[str, Any] | None = None,
    ml_metrics: dict[str, Any] | None = None,
    llmft_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    target_date_str = pd.Timestamp(target_date).strftime("%Y-%m-%d")
    target_ts = pd.Timestamp(target_date)

    weekly = week_signals_df.copy()
    weekly["confidence_pct"] = pd.to_numeric(weekly["confidence_pct"], errors="coerce")
    weekly["total_score"] = pd.to_numeric(weekly["total_score"], errors="coerce")
    signal_counts = {str(k): int(v) for k, v in weekly["signal"].value_counts().to_dict().items()}

    signals_all = signals_df.copy()
    signals_all["date"] = pd.to_datetime(signals_all["date"], errors="coerce")
    trailing = signals_all[
        signals_all["date"].notna()
        & (signals_all["date"] <= target_ts)
        & (signals_all["date"] > (target_ts - pd.Timedelta(weeks=12)))
    ].copy()
    trailing_counts = {str(k): int(v) for k, v in trailing["signal"].value_counts().to_dict().items()}

    component_cols = [
        "trend_score",
        "volatility_score",
        "relative_value_score",
        "quality_spread_score",
        "fx_score",
        "inventory_urgency_score",
        "supplier_premium_score",
    ]
    component_means: dict[str, float | None] = {}
    for col in component_cols:
        if col in weekly.columns:
            series = pd.to_numeric(weekly[col], errors="coerce").dropna()
            component_means[col] = None if series.empty else round(float(series.mean()), 4)

    pending_by_micron: dict[int, float] = {}
    for micron in sorted(weekly["micron"].astype(int).unique().tolist()):
        pending_by_micron[micron] = float(Allocator._pending_kg_for_micron(pending_df, int(micron), target_ts))

    alloc_map = {int(row["micron"]): row for row in allocation_result.get("allocations", [])}
    micron_rows: list[dict[str, Any]] = []
    for _, row in weekly.sort_values("micron").iterrows():
        micron = int(row["micron"])
        alloc = alloc_map.get(micron, {})
        micron_rows.append(
            {
                "micron": micron,
                "signal": str(row["signal"]),
                "confidence_pct": _safe_int(row.get("confidence_pct")),
                "total_score": _safe_round(row.get("total_score"), 4),
                "market_price_usd_kg": _safe_round(market_row.get(f"mic_{micron}_usd"), 4),
                "ema_cross_4v12": _safe_round(market_row.get(f"mic_{micron}_ema_cross"), 6),
                "relative_percentile_156w": _safe_round(market_row.get(f"mic_{micron}_pctl_156w"), 2),
                "zscore_52w": _safe_round(market_row.get(f"mic_{micron}_zscore_52w"), 4),
                "rolling_monthly_consumption_kg": _safe_round(ops_row.get(f"rolling_monthly_consumption_{micron}"), 2),
                "months_since_last_purchase": _safe_round(ops_row.get(f"months_since_last_purchase_{micron}"), 3),
                "weekly_avg_premium_bps": _safe_round(ops_row.get(f"weekly_avg_premium_{micron}"), 2),
                "pending_contracts_kg": round(float(pending_by_micron.get(micron, 0.0)), 2),
                "recommended_kg": _safe_int(alloc.get("recommended_kg", 0)),
                "coverage_current_weeks": _safe_round(alloc.get("coverage_current_weeks"), 3),
                "coverage_after_purchase_weeks": _safe_round(alloc.get("coverage_after_purchase_weeks"), 3),
                "urgency_label": str(alloc.get("urgency_label", alloc.get("urgency", "MODERATE"))),
            }
        )

    backtest_ctx = None
    if isinstance(backtest_results, dict) and backtest_results:
        wa = backtest_results.get("strategies", {}).get("wooladvisor", {})
        bt_period = backtest_results.get("test_period", {})
        backtest_ctx = {
            "test_period": {
                "start": bt_period.get("start"),
                "end": bt_period.get("end"),
                "weeks": bt_period.get("weeks"),
            },
            "wooladvisor": {
                "total_avg_cost_usd_kg": wa.get("total_avg_cost_usd_kg"),
                "cost_delta_vs_naive_pct": wa.get("cost_delta_vs_naive_pct"),
                "cost_delta_vs_actual_pct": wa.get("cost_delta_vs_actual_pct"),
                "signal_stability": wa.get("signal_stability"),
                "buy_precision": wa.get("buy_precision"),
                "total_savings_usd": wa.get("total_savings_usd"),
                "total_savings_vs_actual_usd": wa.get("total_savings_vs_actual_usd"),
            },
        }

    return {
        "target_date": target_date_str,
        "coverage": {
            "signals": _date_span(signals_df, "date"),
            "market_features": _date_span(market_df, "date"),
            "ops_features": _date_span(ops_df, "date"),
            "pending_contracts_rows": int(len(pending_df)),
        },
        "weekly_signal_distribution": signal_counts,
        "trailing_12w_signal_distribution": trailing_counts,
        "confidence_stats": {
            "mean": _safe_round(weekly["confidence_pct"].mean(), 2),
            "min": _safe_round(weekly["confidence_pct"].min(), 2),
            "max": _safe_round(weekly["confidence_pct"].max(), 2),
        },
        "score_component_means": component_means,
        "allocation_summary": {
            "buy_rows": int(sum(1 for row in allocation_result.get("allocations", []) if str(row.get("signal")) == "BUY")),
            "total_recommended_kg": int(allocation_result.get("total_recommended_kg", 0)),
            "total_estimated_cost_usd": float(allocation_result.get("total_estimated_cost_usd", 0.0)),
            "global_signal": str(allocation_result.get("global_signal", "WAIT")),
        },
        "market_context_snapshot": {
            "audusd_momentum": _safe_round(market_row.get("audusd_momentum"), 6),
            "spread_fine_coarse": _safe_round(market_row.get("spread_fine_coarse"), 6),
            "spread_slope_8w": _safe_round(market_row.get("spread_slope_8w"), 6),
            "avg_lead_time_days": _safe_round(ops_row.get("avg_lead_time_days"), 3),
            "lead_time_trend": _safe_round(ops_row.get("lead_time_trend"), 3),
            "herfindahl_supplier": _safe_round(ops_row.get("herfindahl_supplier"), 6),
        },
        "by_micron": micron_rows,
        "backtest_context": backtest_ctx,
        "ml_metrics": ml_metrics or None,
        "llmft_stats": llmft_stats or None,
    }


def _build_decision_json(
    week_signals: pd.DataFrame,
    allocation_result: dict[str, Any],
    analysis_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    alloc_by_mic = {int(row["micron"]): row for row in allocation_result.get("allocations", [])}
    merged = []
    for _, row in week_signals.sort_values("micron").iterrows():
        micron = int(row["micron"])
        alloc = alloc_by_mic.get(micron, {})
        merged.append(
            {
                "micron": micron,
                "signal": str(row["signal"]),
                "confidence_pct": int(row["confidence_pct"]),
                "key_factors": _parse_key_factors(row.get("key_factors_json", "[]")),
                "recommended_kg": int(alloc.get("recommended_kg", 0)),
                "urgency": str(alloc.get("urgency_label", alloc.get("urgency", "MODERATE"))),
                "estimated_cost_usd": float(alloc.get("estimated_cost_usd", 0.0)),
            }
        )

    return {
        "report_date": str(allocation_result.get("date")),
        "global_signal": allocation_result.get("global_signal"),
        "signals": merged,
        "total_recommended_kg": int(allocation_result.get("total_recommended_kg", 0)),
        "total_estimated_cost_usd": float(allocation_result.get("total_estimated_cost_usd", 0.0)),
        "analysis_context": analysis_context or {},
    }


def _print_console_summary(report: dict[str, Any]) -> None:
    print("\n=== WoolAdvisor Weekly Summary ===")
    print(f"Fecha reporte: {report['report_date']}")
    print("Senales por micronaje:")
    print("micron | signal | confidence_pct | recommended_kg | estimated_cost_usd")
    for row in sorted(report.get("signals", []), key=lambda item: int(item["micron"])):
        print(
            f"{int(row['micron']):>6} | {str(row['signal']):>6} | {int(row['confidence_pct']):>14} | "
            f"{int(row['recommended_kg']):>14,} | {float(row['estimated_cost_usd']):>18,.2f}"
        )
    print(
        f"Recomendacion total: {int(report['total_recommended_kg']):,} kg | "
        f"USD ${float(report['total_estimated_cost_usd']):,.2f}"
    )
    print("Executive summary:")
    print(report.get("executive_summary_es", ""))
    print("=================================\n")


def _safe_pct(count: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return (float(count) / float(total)) * 100.0


def _validate_signals_df(signals_df: pd.DataFrame) -> pd.DataFrame:
    required_cols = ["date", "micron", "signal", "confidence_pct", "total_score", "key_factors_json"]
    scoped = signals_df.copy()
    for col in required_cols:
        if col not in scoped.columns:
            raise ValueError(f"signals_df sin columna obligatoria: {col}")
    scoped["date"] = pd.to_datetime(scoped["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    scoped["micron"] = pd.to_numeric(scoped["micron"], errors="coerce")
    scoped["confidence_pct"] = pd.to_numeric(scoped["confidence_pct"], errors="coerce")
    scoped["total_score"] = pd.to_numeric(scoped["total_score"], errors="coerce")
    scoped["signal"] = scoped["signal"].astype(str).str.upper().str.strip()
    valid_signal = scoped["signal"].isin({"BUY", "HOLD", "WAIT"})
    if not valid_signal.all():
        invalid = sorted(scoped.loc[~valid_signal, "signal"].dropna().unique().tolist())
        raise ValueError(f"signals_df contiene signals invalidas: {invalid}")
    if scoped["micron"].isna().any():
        raise ValueError("signals_df contiene micron no numerico.")
    if scoped["confidence_pct"].isna().any() or ((scoped["confidence_pct"] < 30) | (scoped["confidence_pct"] > 95)).any():
        raise ValueError("signals_df contiene confidence_pct fuera de [30,95].")
    if scoped["total_score"].isna().any() or ((scoped["total_score"] < 0.0) | (scoped["total_score"] > 1.0)).any():
        raise ValueError("signals_df contiene total_score fuera de [0,1].")
    scoped["micron"] = scoped["micron"].astype(int)
    scoped["confidence_pct"] = scoped["confidence_pct"].round().astype(int)
    scoped["total_score"] = scoped["total_score"].astype(float)
    return scoped[required_cols].sort_values(["date", "micron"]).reset_index(drop=True)


def _agreement_rate(left_df: pd.DataFrame, right_df: pd.DataFrame) -> float | None:
    left = left_df[["date", "micron", "signal"]].copy().rename(columns={"signal": "signal_left"})
    right = right_df[["date", "micron", "signal"]].copy().rename(columns={"signal": "signal_right"})
    merged = left.merge(right, on=["date", "micron"], how="inner")
    if merged.empty:
        return None
    return float((merged["signal_left"] == merged["signal_right"]).mean() * 100.0)


def run_weekly(
    date_arg: str | None = None,
    run_backtest: bool = False,
    dry_run: bool = False,
    decision_backend: str = "rules",
    train_ml: bool = False,
) -> int:
    run_id = f"weekly-{int(datetime.now(UTC).timestamp() * 1000)}"
    _load_env_file()
    # region agent log
    _debug_log(
        run_id=run_id,
        hypothesis_id="H1",
        location="src/run/weekly_run.py:run_weekly",
        message="Environment snapshot after loading .env",
        data={
            "has_openai_key": bool(os.getenv("OPENAI_API_KEY")),
            "has_anthropic_key": bool(os.getenv("ANTHROPIC_API_KEY")),
            "narrator_model": str(os.getenv("NARRATOR_MODEL", "")).strip() or None,
            "openai_reasoning_effort": str(os.getenv("OPENAI_REASONING_EFFORT", "")).strip() or None,
            "decision_backend": decision_backend,
            "dry_run": dry_run,
        },
    )
    # endregion
    provisional_date = date_arg or datetime.now(UTC).strftime("%Y-%m-%d")
    logger = RunLogger(dry_run=dry_run, report_date=provisional_date)
    step_status: dict[int, str] = {}
    context: dict[str, Any] = {}

    def execute_step(step: int, name: str, fn, deps: list[int] | None = None) -> None:
        deps = deps or []
        if any(step_status.get(dep) != "OK" for dep in deps):
            step_status[step] = "SKIPPED"
            logger.log(f"PASO {step}: {name} — SKIPPED — dependencias incompletas")
            return
        start = perf_counter()
        try:
            fn()
            elapsed = perf_counter() - start
            step_status[step] = "OK"
            logger.log(f"PASO {step}: {name} — OK — duracion {elapsed:.2f}s")
        except Exception as exc:
            elapsed = perf_counter() - start
            step_status[step] = "ERROR"
            logger.log(f"PASO {step}: {name} — ERROR — duracion {elapsed:.2f}s")
            logger.log(f"PASO {step}: detalle del error: {exc}")
            logger.log(traceback.format_exc().rstrip())

    def step1_load_configs() -> None:
        context["project_cfg"] = _read_yaml(CONFIG_DIR / "project.yaml")
        context["rules_cfg"] = _read_yaml(CONFIG_DIR / "rules.yaml")
        context["backtest_cfg"] = _read_yaml(CONFIG_DIR / "backtest.yaml")

    def step2_ingest() -> None:
        build_master_main()
        required = ["master_weekly_usd.csv", "ops_purchases.csv", "pending_contracts.csv"]
        missing = [name for name in required if not (PROCESSED_DIR / name).exists()]
        if missing:
            raise FileNotFoundError(f"Faltan archivos de ingesta: {missing}")

    def step3_market_features() -> None:
        master_path = PROCESSED_DIR / "master_weekly_usd.csv"
        market_df = build_market_features(str(master_path))
        market_path = PROCESSED_DIR / "market_features.csv"
        market_path.parent.mkdir(parents=True, exist_ok=True)
        market_df.to_csv(market_path, index=False, date_format="%Y-%m-%d")

    def step4_ops_features() -> None:
        ops_df = build_ops_features(
            str(PROCESSED_DIR / "ops_purchases.csv"),
            str(PROCESSED_DIR / "market_features.csv"),
            context["project_cfg"],
        )
        ops_path = PROCESSED_DIR / "ops_features.csv"
        ops_path.parent.mkdir(parents=True, exist_ok=True)
        ops_df.to_csv(ops_path, index=False, date_format="%Y-%m-%d")

    def step45_train_ml() -> None:
        # F10 se entrena contra etiquetas del motor de reglas actual
        # para habilitar backend ML alternativo sin depender de hand labels.
        teacher_engine = RulesEngine(context["rules_cfg"])
        teacher_signals = teacher_engine.run_all(
            str(PROCESSED_DIR / "market_features.csv"),
            str(PROCESSED_DIR / "ops_features.csv"),
        )
        teacher_signals_path = PROCESSED_DIR / "signals.csv"
        teacher_signals.to_csv(teacher_signals_path, index=False, date_format="%Y-%m-%d")

        dataset = build_training_dataset(
            str(PROCESSED_DIR / "market_features.csv"),
            str(PROCESSED_DIR / "ops_features.csv"),
            str(teacher_signals_path),
        )
        dataset_path = PROCESSED_DIR / "ml_training_signals.csv"
        dataset.to_csv(dataset_path, index=False)

        train_jsonl, valid_jsonl = build_sft_jsonl(dataset)
        sft_train_path = OUTPUT_DIR / "sft_signal_train.jsonl"
        sft_valid_path = OUTPUT_DIR / "sft_signal_valid.jsonl"
        if not dry_run:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            sft_train_path.write_text("\n".join(train_jsonl) + ("\n" if train_jsonl else ""), encoding="utf-8")
            sft_valid_path.write_text("\n".join(valid_jsonl) + ("\n" if valid_jsonl else ""), encoding="utf-8")

        train_result = train_signal_model(dataset_path=dataset_path)
        context["ml_metrics"] = train_result.metrics

    def step5_signals() -> None:
        backend = str(decision_backend).lower()
        if backend == "ml":
            engine = MLSignalEngine()
        elif backend == "llmft":
            engine = LLMFTSignalEngine(rules_config=context["rules_cfg"])
        else:
            engine = RulesEngine(context["rules_cfg"])
        signals_df = engine.run_all(str(PROCESSED_DIR / "market_features.csv"), str(PROCESSED_DIR / "ops_features.csv"))
        signals_df = _validate_signals_df(signals_df)
        target_date = _pick_signal_date(signals_df, date_arg)
        context["target_date"] = target_date
        context["signals_df"] = signals_df.copy()
        context["week_signals_df"] = signals_df[signals_df["date"] == target_date.strftime("%Y-%m-%d")].copy()
        if context["week_signals_df"].empty:
            context["week_signals_df"] = signals_df[
                pd.to_datetime(signals_df["date"], errors="coerce") == target_date
            ].copy()
        if backend == "llmft":
            stats = getattr(engine, "last_stats", {})
            context["llmft_stats"] = stats
            total = int(stats.get("total_predictions", 0))
            cb_open_events = int(stats.get("circuit_breaker_open_events", 0))
            cb_skipped_calls = int(stats.get("circuit_breaker_skipped_calls", 0))
            cb_state = "OPENED" if cb_open_events > 0 else "CLOSED"
            logger.log(
                "LLMFT cobertura y fallback — "
                f"directo: {_safe_pct(int(stats.get('llmft_direct', 0)), total):.2f}% | "
                f"fallback_ml: {_safe_pct(int(stats.get('fallback_ml', 0)), total):.2f}% | "
                f"fallback_rules: {_safe_pct(int(stats.get('fallback_rules', 0)), total):.2f}% | "
                f"latencia_media_ms: {float(stats.get('avg_latency_ms', 0.0)):.1f} | "
                f"cb_state: {cb_state} | "
                f"cb_skipped_calls: {cb_skipped_calls}"
            )
        # region agent log
        signal_counts = context["week_signals_df"]["signal"].value_counts().to_dict()
        _debug_log(
            run_id=run_id,
            hypothesis_id="H1",
            location="src/run/weekly_run.py:step5_signals",
            message="Weekly signal distribution for selected date",
            data={
                "target_date": target_date.strftime("%Y-%m-%d"),
                "backend": backend,
                "rows": int(len(context["week_signals_df"])),
                "signal_counts": {str(k): int(v) for k, v in signal_counts.items()},
                "buy_rows": int((context["week_signals_df"]["signal"] == "BUY").sum()),
            },
        )
        # endregion
        signals_out = PROCESSED_DIR / "signals.csv"
        signals_df.to_csv(signals_out, index=False, date_format="%Y-%m-%d")

    def step76_eval_llmft() -> None:
        if str(decision_backend).lower() != "llmft":
            return
        llmft_df = context.get("signals_df")
        if llmft_df is None or llmft_df.empty:
            return

        rules_df = RulesEngine(context["rules_cfg"]).run_all(
            str(PROCESSED_DIR / "market_features.csv"),
            str(PROCESSED_DIR / "ops_features.csv"),
        )
        rules_df = _validate_signals_df(rules_df)
        agreement_rules = _agreement_rate(llmft_df, rules_df)

        agreement_ml: float | None = None
        try:
            ml_df = MLSignalEngine().run_all(str(PROCESSED_DIR / "market_features.csv"), str(PROCESSED_DIR / "ops_features.csv"))
            ml_df = _validate_signals_df(ml_df)
            agreement_ml = _agreement_rate(llmft_df, ml_df)
        except Exception:
            agreement_ml = None

        dist = llmft_df["signal"].value_counts(normalize=True)
        distribution = {
            "BUY": round(float(dist.get("BUY", 0.0) * 100.0), 2),
            "HOLD": round(float(dist.get("HOLD", 0.0) * 100.0), 2),
            "WAIT": round(float(dist.get("WAIT", 0.0) * 100.0), 2),
        }
        stats = context.get("llmft_stats", {})
        payload = {
            "agreement_vs_rules": None if agreement_rules is None else round(agreement_rules, 4),
            "agreement_vs_ml": None if agreement_ml is None else round(agreement_ml, 4),
            "signal_distribution_pct": distribution,
            "coverage_no_fallback_pct": round(float(stats.get("coverage_no_fallback_pct", 0.0)), 4),
            "avg_latency_ms": round(float(stats.get("avg_latency_ms", 0.0)), 4),
        }

        if not dry_run:
            out_dir = OUTPUT_DIR / "ml"
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "llmft_eval.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.log(
            "F11 eval — "
            f"agreement_vs_rules: {payload['agreement_vs_rules']} | "
            f"agreement_vs_ml: {payload['agreement_vs_ml']} | "
            f"coverage_no_fallback_pct: {payload['coverage_no_fallback_pct']:.2f} | "
            f"avg_latency_ms: {payload['avg_latency_ms']:.1f}"
        )

    def step6_allocator() -> None:
        target_date: pd.Timestamp = context["target_date"]
        ops_df = pd.read_csv(PROCESSED_DIR / "ops_features.csv", parse_dates=["date"])
        market_df = pd.read_csv(PROCESSED_DIR / "market_features.csv", parse_dates=["date"])
        pending_df = pd.read_csv(PROCESSED_DIR / "pending_contracts.csv")
        ops_row = _latest_row_on_or_before(ops_df, "date", target_date)
        market_row = _latest_row_on_or_before(market_df, "date", target_date)
        alloc_cfg = {
            "coverage_target_weeks": context["rules_cfg"].get("coverage_target_weeks", 10),
            "lot_size_kg": context["backtest_cfg"].get("lot_size_kg", 22000),
        }
        allocator = Allocator(alloc_cfg)
        week_signals = context["week_signals_df"].to_dict(orient="records")
        context["allocation_result"] = allocator.allocate(week_signals, ops_row, pending_df, market_row)
        context["ops_df"] = ops_df
        context["market_df"] = market_df
        context["pending_df"] = pending_df
        context["ops_row"] = ops_row
        context["market_row"] = market_row

    def step7_narrator() -> None:
        analysis_context = _build_analysis_context(
            target_date=context["target_date"],
            signals_df=context["signals_df"],
            week_signals_df=context["week_signals_df"],
            allocation_result=context["allocation_result"],
            market_df=context["market_df"],
            ops_df=context["ops_df"],
            market_row=context["market_row"],
            ops_row=context["ops_row"],
            pending_df=context["pending_df"],
            backtest_results=context.get("backtest_results"),
            ml_metrics=context.get("ml_metrics"),
            llmft_stats=context.get("llmft_stats"),
        )
        decision_json = _build_decision_json(
            context["week_signals_df"],
            context["allocation_result"],
            analysis_context=analysis_context,
        )
        context["report"] = narrate(decision_json)

    def step8_save_outputs() -> None:
        report: dict[str, Any] = context["report"]
        report_date = report["report_date"]
        context["report_date"] = report_date
        if dry_run:
            return
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        generated_at = str(report.get("generated_at", "")).strip()
        generated_ts = pd.to_datetime(generated_at, errors="coerce")
        if pd.isna(generated_ts):
            generated_ts = pd.Timestamp(datetime.now(UTC))
        stamp = generated_ts.strftime("%Y-%m-%d_%H%M%S")
        out_path = OUTPUT_DIR / f"report_{stamp}.json"
        with out_path.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False)

    def step75_backtest() -> None:
        result = BacktestSimulator(context["backtest_cfg"]).run(
            persist_outputs=not dry_run,
            print_summary=True,
        )
        context["backtest_results"] = result.results

    def step9_print_summary() -> None:
        _print_console_summary(context["report"])

    execute_step(1, "leer configuraciones", step1_load_configs)
    execute_step(2, "ingesta", step2_ingest, deps=[1])
    execute_step(3, "features de mercado", step3_market_features, deps=[2])
    execute_step(4, "features operativas", step4_ops_features, deps=[3])
    if train_ml:
        execute_step(45, "entrenamiento ML F10", step45_train_ml, deps=[4])
    execute_step(5, "motor de senales", step5_signals, deps=[4])
    execute_step(6, "allocator", step6_allocator, deps=[4, 5])
    execute_step(7, "narrator", step7_narrator, deps=[5, 6])
    if run_backtest:
        execute_step(75, "backtest completo", step75_backtest, deps=[5])
        execute_step(76, "evaluacion F11 llmft", step76_eval_llmft, deps=[5, 75])
    execute_step(8, "guardar outputs", step8_save_outputs, deps=[7])
    execute_step(9, "resumen en consola", step9_print_summary, deps=[7])

    failed = sorted(step for step, status in step_status.items() if status == "ERROR")
    ok = sorted(step for step, status in step_status.items() if status == "OK")
    skipped = sorted(step for step, status in step_status.items() if status == "SKIPPED")
    logger.log(f"RESUMEN FINAL — OK: {ok} — ERROR: {failed} — SKIPPED: {skipped}")
    return 1 if failed else 0


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ejecucion semanal de WoolAdvisor")
    parser.add_argument("--date", type=str, default=None, help="Fecha especifica YYYY-MM-DD")
    parser.add_argument("--backtest", action="store_true", help="Ejecuta backtest completo")
    parser.add_argument("--dry-run", action="store_true", help="Ejecuta pipeline sin guardar outputs ni logs")
    parser.add_argument(
        "--decision-backend",
        type=str,
        default="rules",
        choices=["rules", "ml", "llmft"],
        help="Backend de decision para el paso de senales",
    )
    parser.add_argument(
        "--train-ml",
        action="store_true",
        help="Construye dataset F10 y entrena modelo supervisado antes de correr",
    )
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    raise SystemExit(
        run_weekly(
            date_arg=args.date,
            run_backtest=args.backtest,
            dry_run=args.dry_run,
            decision_backend=args.decision_backend,
            train_ml=args.train_ml,
        )
    )


if __name__ == "__main__":
    main()
