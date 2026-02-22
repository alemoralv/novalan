"""
Entrena modelo supervisado para predecir senales BUY/HOLD/WAIT.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score

from src.ml.build_training_dataset import build_training_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "data" / "output" / "ml"

DEFAULT_DATASET_PATH = PROCESSED_DIR / "ml_training_signals.csv"
DEFAULT_MODEL_PATH = MODEL_DIR / "signal_model.joblib"
DEFAULT_METRICS_PATH = MODEL_DIR / "signal_model_metrics.json"

TARGET_COLUMN = "signal_label"
DROP_COLUMNS = {"date", "signal", "confidence_pct", "total_score"}


@dataclass
class TrainResult:
    model_path: Path
    metrics_path: Path
    metrics: dict[str, Any]


def _load_or_build_dataset(dataset_path: Path) -> pd.DataFrame:
    if dataset_path.exists():
        return pd.read_csv(dataset_path)
    return build_training_dataset(
        str(PROCESSED_DIR / "market_features.csv"),
        str(PROCESSED_DIR / "ops_features.csv"),
        str(PROCESSED_DIR / "signals.csv"),
    )


def _feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    features = df.drop(columns=[col for col in DROP_COLUMNS if col in df.columns], errors="ignore").copy()
    if TARGET_COLUMN not in features.columns:
        raise KeyError(f"No existe columna objetivo '{TARGET_COLUMN}' en dataset.")
    y = pd.to_numeric(features[TARGET_COLUMN], errors="coerce").fillna(0).astype(int)
    features = features.drop(columns=[TARGET_COLUMN], errors="ignore")

    for col in features.columns:
        if features[col].dtype == "object":
            features[col] = pd.to_numeric(features[col], errors="coerce")
    features = features.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    feature_names = features.columns.tolist()
    return features, y, feature_names


def _time_split(df: pd.DataFrame, holdout_weeks: int = 12) -> tuple[pd.DataFrame, pd.DataFrame]:
    scoped = df.copy()
    scoped["date"] = pd.to_datetime(scoped["date"], errors="coerce")
    scoped = scoped.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    unique_dates = sorted(scoped["date"].dt.normalize().unique())
    if len(unique_dates) <= holdout_weeks + 4:
        split = int(len(scoped) * 0.8)
        return scoped.iloc[:split].copy(), scoped.iloc[split:].copy()
    cutoff = unique_dates[-holdout_weeks]
    train = scoped[scoped["date"] < cutoff].copy()
    test = scoped[scoped["date"] >= cutoff].copy()
    return train, test


def train_signal_model(dataset_path: Path = DEFAULT_DATASET_PATH) -> TrainResult:
    df = _load_or_build_dataset(dataset_path)
    train_df, test_df = _time_split(df)
    if train_df.empty or test_df.empty:
        raise ValueError("No hay suficientes datos para train/test split.")

    x_train, y_train, feature_names = _feature_matrix(train_df)
    x_test, y_test, _ = _feature_matrix(test_df)

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=10,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    model.fit(x_train, y_train)
    preds = model.predict(x_test)

    acc = float(accuracy_score(y_test, preds))
    macro_f1 = float(f1_score(y_test, preds, average="macro"))
    report = classification_report(y_test, preds, output_dict=True, zero_division=0)
    importances = sorted(
        [{"feature": feature, "importance": float(imp)} for feature, imp in zip(feature_names, model.feature_importances_, strict=False)],
        key=lambda item: item["importance"],
        reverse=True,
    )[:25]

    artifact = {"model": model, "feature_names": feature_names, "label_mapping": {0: "WAIT", 1: "HOLD", 2: "BUY"}}
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, DEFAULT_MODEL_PATH)

    metrics = {
        "n_rows": int(len(df)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "classification_report": report,
        "top_features": importances,
    }
    DEFAULT_METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return TrainResult(model_path=DEFAULT_MODEL_PATH, metrics_path=DEFAULT_METRICS_PATH, metrics=metrics)


def main() -> None:
    result = train_signal_model()
    print(f"Modelo guardado en: {result.model_path}")
    print(f"Metricas guardadas en: {result.metrics_path}")
    print(f"Accuracy test: {result.metrics['accuracy']:.4f} | Macro F1: {result.metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()

