"""
Motor de senales F11 usando inferencia LLM fine-tuned con fallback robusto.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from time import monotonic, perf_counter
from typing import Any

import numpy as np
import pandas as pd

from src.ml.build_training_dataset import _features_for_micron
from src.ml.llmft_inference import LLMFTInferenceError, predict_signal
from src.signal.ml_engine import DEFAULT_MODEL_PATH, MLSignalEngine
from src.signal.rules_engine import RulesEngine, load_rules_config

REQUIRED_SIGNAL_COLS = ["date", "micron", "signal", "confidence_pct", "total_score", "key_factors_json"]
VALID_SIGNALS = {"BUY", "HOLD", "WAIT"}


def _target_microns_from_market(market_df: pd.DataFrame) -> list[int]:
    pattern = re.compile(r"^mic_(\d+)_pctl_156w$")
    found: set[int] = set()
    for col in market_df.columns:
        match = pattern.match(col)
        if match:
            found.add(int(match.group(1)))
    return sorted(found)


def _to_number(value: Any, default: float = 0.0) -> float:
    parsed = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(parsed):
        return float(default)
    return float(parsed)


def _normalize_signal(value: Any) -> str:
    normalized = str(value).strip().upper()
    return normalized if normalized in VALID_SIGNALS else "WAIT"


def _normalize_confidence(value: Any) -> int:
    return int(np.clip(round(_to_number(value, default=50.0)), 30, 95))


def _normalize_total_score(value: Any) -> float:
    return float(np.clip(_to_number(value, default=0.5), 0.0, 1.0))


def _normalize_key_factors(raw: Any) -> str:
    if isinstance(raw, list):
        payload = [str(item) for item in raw]
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            payload = []
        else:
            try:
                parsed = json.loads(text)
                payload = [str(item) for item in parsed] if isinstance(parsed, list) else [text]
            except json.JSONDecodeError:
                payload = [text]
    else:
        payload = []
    return json.dumps(payload, ensure_ascii=False)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    value = str(raw).strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    return default


def _env_int(name: str, default: int, min_value: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        parsed = int(raw)
    except ValueError:
        return default
    return max(min_value, parsed)


def _env_float(name: str, default: float, min_value: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        parsed = float(raw)
    except ValueError:
        return default
    return max(min_value, parsed)


def _empty_stats() -> dict[str, Any]:
    return {
        "total_predictions": 0,
        "llmft_direct": 0,
        "fallback_ml": 0,
        "fallback_rules": 0,
        "llm_errors": 0,
        "avg_latency_ms": 0.0,
        "coverage_no_fallback_pct": 0.0,
        "circuit_breaker_open_events": 0,
        "circuit_breaker_skipped_calls": 0,
        "consecutive_failures_max": 0,
    }


def _finalize_signals_df(signals_df: pd.DataFrame) -> pd.DataFrame:
    scoped = signals_df.copy()
    for col in REQUIRED_SIGNAL_COLS:
        if col not in scoped.columns:
            scoped[col] = None

    scoped["date"] = pd.to_datetime(scoped["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    scoped["micron"] = pd.to_numeric(scoped["micron"], errors="coerce").fillna(0).astype(int)
    scoped["signal"] = scoped["signal"].map(_normalize_signal)
    scoped["confidence_pct"] = scoped["confidence_pct"].map(_normalize_confidence).astype(int)
    scoped["total_score"] = scoped["total_score"].map(_normalize_total_score).astype(float)
    scoped["key_factors_json"] = scoped["key_factors_json"].map(_normalize_key_factors)

    scoped = scoped[REQUIRED_SIGNAL_COLS].sort_values(["date", "micron"]).reset_index(drop=True)
    return scoped


class LLMFTSignalEngine:
    def __init__(self, rules_config: dict[str, Any] | None = None):
        self.rules_engine = RulesEngine(rules_config or load_rules_config())
        self.ml_engine: MLSignalEngine | None = MLSignalEngine() if Path(DEFAULT_MODEL_PATH).exists() else None
        self.cb_enabled = _env_bool("WOOL_LLMFT_CB_ENABLED", default=True)
        self.cb_fail_threshold = _env_int("WOOL_LLMFT_CB_FAIL_THRESHOLD", default=3, min_value=1)
        self.cb_cooldown_sec = _env_float("WOOL_LLMFT_CB_COOLDOWN_SEC", default=60.0, min_value=1.0)
        self._cb_open_until = 0.0
        self._cb_consecutive_failures = 0
        self._now = monotonic
        self.last_stats: dict[str, Any] = _empty_stats()

    def _is_breaker_open(self, now_ts: float) -> bool:
        if not self.cb_enabled:
            return False
        if self._cb_open_until <= 0:
            return False
        if now_ts >= self._cb_open_until:
            self._cb_open_until = 0.0
            self._cb_consecutive_failures = 0
            return False
        return True

    def _register_llm_success(self) -> None:
        self._cb_consecutive_failures = 0

    def _register_llm_failure(self, now_ts: float) -> bool:
        if not self.cb_enabled:
            return False
        self._cb_consecutive_failures += 1
        if self._cb_consecutive_failures < self.cb_fail_threshold:
            return False
        if self._is_breaker_open(now_ts):
            return False
        self._cb_open_until = now_ts + self.cb_cooldown_sec
        return True

    def _predict_with_ml_fallback(self, market_row: pd.Series, ops_row: pd.Series, micron: int) -> dict[str, Any]:
        if self.ml_engine is None:
            raise LLMFTInferenceError("Modelo ML no disponible para fallback.")
        row_features = self.ml_engine._row_features(market_row=market_row, ops_row=ops_row, micron=micron)
        x_row = pd.DataFrame([row_features], columns=self.ml_engine.feature_names)
        pred_label = int(self.ml_engine.model.predict(x_row)[0])
        probs = self.ml_engine.model.predict_proba(x_row)[0] if hasattr(self.ml_engine.model, "predict_proba") else None
        confidence_pct = 50
        total_score = 0.5
        if probs is not None:
            max_prob = float(np.max(probs))
            confidence_pct = int(np.clip(round(max_prob * 100), 30, 95))
            if len(probs) >= 3:
                total_score = float(np.clip(probs[1] * 0.5 + probs[2], 0.0, 1.0))
        return {
            "signal": self.ml_engine.label_mapping.get(pred_label, "WAIT"),
            "confidence_pct": confidence_pct,
            "total_score": total_score,
            "key_factors_json": ["fallback_ml: prediccion supervisada F10"],
        }

    def _predict_with_rules_fallback(self, market_row: pd.Series, ops_row: pd.Series, micron: int) -> dict[str, Any]:
        result = self.rules_engine.score_week(market_row=market_row, ops_row=ops_row, micron=micron)
        return {
            "signal": result["signal"],
            "confidence_pct": result["confidence_pct"],
            "total_score": result["total_score"],
            "key_factors_json": result.get("key_factors", []),
        }

    def run_all(self, market_features_csv: str, ops_features_csv: str) -> pd.DataFrame:
        # Cada corrida reinicia el estado de breaker para evitar contaminar runs independientes.
        self._cb_open_until = 0.0
        self._cb_consecutive_failures = 0
        market_df = pd.read_csv(market_features_csv, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
        ops_df = pd.read_csv(ops_features_csv, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
        microns = _target_microns_from_market(market_df)
        ops_by_date = ops_df.set_index("date")

        rows: list[dict[str, Any]] = []
        latency_ms: list[float] = []
        llmft_direct = 0
        fallback_ml = 0
        fallback_rules = 0
        llm_errors = 0
        cb_open_events = 0
        cb_skipped_calls = 0
        consecutive_failures_max = 0

        def _predict_fallback_only(market_row: pd.Series, ops_row: pd.Series, micron: int) -> tuple[dict[str, Any], str]:
            try:
                fallback_output = self._predict_with_ml_fallback(market_row=market_row, ops_row=ops_row, micron=micron)
                return fallback_output, "ml"
            except Exception:
                return self._predict_with_rules_fallback(market_row=market_row, ops_row=ops_row, micron=micron), "rules"

        for _, market_row in market_df.iterrows():
            date = pd.to_datetime(market_row.get("date"), errors="coerce")
            if pd.isna(date):
                continue
            ops_row = ops_by_date.loc[date] if date in ops_by_date.index else pd.Series(dtype=float)
            for micron in microns:
                features = _features_for_micron(market_row=market_row, ops_row=ops_row, micron=micron)
                base = {"date": date.strftime("%Y-%m-%d"), "micron": int(micron)}
                now_ts = self._now()
                if self._is_breaker_open(now_ts):
                    output, fallback_used = _predict_fallback_only(market_row=market_row, ops_row=ops_row, micron=micron)
                    cb_skipped_calls += 1
                    if fallback_used == "ml":
                        fallback_ml += 1
                    else:
                        fallback_rules += 1
                else:
                    llm_start = perf_counter()
                    try:
                        output = predict_signal(features)
                        if not isinstance(output, dict):
                            raise LLMFTInferenceError("Respuesta llmft invalida: no es objeto JSON.")
                        latency_ms.append((perf_counter() - llm_start) * 1000.0)
                        llmft_direct += 1
                        self._register_llm_success()
                    except Exception:
                        latency_ms.append((perf_counter() - llm_start) * 1000.0)
                        llm_errors += 1
                        opened = self._register_llm_failure(self._now())
                        consecutive_failures_max = max(consecutive_failures_max, self._cb_consecutive_failures)
                        if opened:
                            cb_open_events += 1
                        output, fallback_used = _predict_fallback_only(market_row=market_row, ops_row=ops_row, micron=micron)
                        if fallback_used == "ml":
                            fallback_ml += 1
                        else:
                            fallback_rules += 1

                rows.append(
                    {
                        "date": base["date"],
                        "micron": base["micron"],
                        "signal": _normalize_signal(output.get("signal")),
                        "confidence_pct": _normalize_confidence(output.get("confidence_pct")),
                        "total_score": round(_normalize_total_score(output.get("total_score")), 6),
                        "key_factors_json": _normalize_key_factors(output.get("key_factors_json")),
                    }
                )

        if not rows:
            self.last_stats = _empty_stats()
            return pd.DataFrame(columns=REQUIRED_SIGNAL_COLS)

        signals_df = _finalize_signals_df(pd.DataFrame(rows))
        total = len(signals_df)
        consecutive_failures_max = max(consecutive_failures_max, self._cb_consecutive_failures)
        self.last_stats = {
            "total_predictions": total,
            "llmft_direct": int(llmft_direct),
            "fallback_ml": int(fallback_ml),
            "fallback_rules": int(fallback_rules),
            "llm_errors": int(llm_errors),
            "avg_latency_ms": float(np.mean(latency_ms)) if latency_ms else 0.0,
            "coverage_no_fallback_pct": float((llmft_direct / total) * 100.0 if total else 0.0),
            "circuit_breaker_open_events": int(cb_open_events),
            "circuit_breaker_skipped_calls": int(cb_skipped_calls),
            "consecutive_failures_max": int(consecutive_failures_max),
        }
        return signals_df
