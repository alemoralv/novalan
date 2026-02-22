"""
Motor de senales basado en modelo supervisado entrenado en F10.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.ml.build_training_dataset import _features_for_micron


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "data" / "output" / "ml" / "signal_model.joblib"


def _target_microns_from_market(market_df: pd.DataFrame) -> list[int]:
    pattern = re.compile(r"^mic_(\d+)_pctl_156w$")
    found: set[int] = set()
    for col in market_df.columns:
        match = pattern.match(col)
        if match:
            found.add(int(match.group(1)))
    return sorted(found)


class MLSignalEngine:
    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH):
        artifact = joblib.load(model_path)
        self.model = artifact["model"]
        self.feature_names: list[str] = list(artifact["feature_names"])
        mapping = artifact.get("label_mapping", {0: "WAIT", 1: "HOLD", 2: "BUY"})
        self.label_mapping = {int(key): str(value) for key, value in mapping.items()}

    def _row_features(self, market_row: pd.Series, ops_row: pd.Series, micron: int) -> dict[str, float]:
        features = _features_for_micron(market_row=market_row, ops_row=ops_row, micron=micron)
        row = {}
        for feature_name in self.feature_names:
            value = features.get(feature_name, 0.0)
            numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
            row[feature_name] = 0.0 if pd.isna(numeric) else float(numeric)
        return row

    def run_all(self, market_features_csv: str, ops_features_csv: str) -> pd.DataFrame:
        market_df = pd.read_csv(market_features_csv, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
        ops_df = pd.read_csv(ops_features_csv, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
        microns = _target_microns_from_market(market_df)
        ops_by_date = ops_df.set_index("date")

        feature_rows: list[dict[str, float]] = []
        index_rows: list[dict[str, Any]] = []
        for _, market_row in market_df.iterrows():
            date = pd.to_datetime(market_row["date"], errors="coerce")
            if pd.isna(date):
                continue
            ops_row = ops_by_date.loc[date] if date in ops_by_date.index else pd.Series(dtype=float)
            for micron in microns:
                feature_rows.append(self._row_features(market_row=market_row, ops_row=ops_row, micron=micron))
                index_rows.append({"date": date.strftime("%Y-%m-%d"), "micron": int(micron)})

        if not feature_rows:
            return pd.DataFrame(columns=["date", "micron", "signal", "confidence_pct", "total_score", "key_factors_json"])

        x_all = pd.DataFrame(feature_rows, columns=self.feature_names)
        pred_labels = self.model.predict(x_all)
        probs_all = self.model.predict_proba(x_all) if hasattr(self.model, "predict_proba") else None

        rows: list[dict[str, Any]] = []
        for idx, base in enumerate(index_rows):
            pred_label = int(pred_labels[idx])
            signal = self.label_mapping.get(pred_label, "WAIT")
            confidence_pct = 50
            total_score = 0.5
            if probs_all is not None:
                probs = probs_all[idx]
                max_prob = float(np.max(probs))
                confidence_pct = int(np.clip(round(max_prob * 100), 30, 95))
                if len(probs) >= 3:
                    total_score = float(np.clip(probs[1] * 0.5 + probs[2], 0.0, 1.0))

            rows.append(
                {
                    "date": base["date"],
                    "micron": base["micron"],
                    "signal": signal,
                    "confidence_pct": confidence_pct,
                    "total_score": round(total_score, 6),
                    "key_factors_json": '["ml_backend: prediccion supervisada F10"]',
                }
            )

        return pd.DataFrame(rows).sort_values(["date", "micron"]).reset_index(drop=True)

