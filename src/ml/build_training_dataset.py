"""
Construye datasets para F10 (ML supervision + SFT).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "data" / "output"

DEFAULT_MARKET_PATH = PROCESSED_DIR / "market_features.csv"
DEFAULT_OPS_PATH = PROCESSED_DIR / "ops_features.csv"
DEFAULT_SIGNALS_PATH = PROCESSED_DIR / "signals.csv"
DEFAULT_TRAINING_PATH = PROCESSED_DIR / "ml_training_signals.csv"
DEFAULT_SFT_TRAIN_PATH = OUTPUT_DIR / "sft_signal_train.jsonl"
DEFAULT_SFT_VALID_PATH = OUTPUT_DIR / "sft_signal_valid.jsonl"

TARGET_COLS = {"signal", "confidence_pct", "total_score", "date", "micron"}


def _safe_numeric(value: Any) -> float | None:
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(numeric):
        return None
    return float(numeric)


def _features_for_micron(market_row: pd.Series, ops_row: pd.Series, micron: int) -> dict[str, float | None]:
    features: dict[str, float | None] = {"micron": float(micron)}

    micron_market_prefix = f"mic_{micron}_"
    for col in market_row.index:
        if col in {"date"}:
            continue
        if col.startswith(micron_market_prefix):
            # Ejemplo: mic_20_ema_cross -> market_ema_cross
            features[f"market_{col[len(micron_market_prefix):]}"] = _safe_numeric(market_row[col])
        elif col.startswith("mic_"):
            # Omitimos columnas de otros micronajes para evitar leakage cruzado.
            continue
        else:
            features[f"market_{col}"] = _safe_numeric(market_row[col])

    micron_ops_suffixes = [
        "rolling_monthly_consumption",
        "months_since_last_purchase",
        "purchase_frequency_quarterly",
        "weekly_avg_premium",
        "weekly_kg",
        "weekly_purchases",
    ]
    for suffix in micron_ops_suffixes:
        features[f"ops_{suffix}"] = _safe_numeric(ops_row.get(f"{suffix}_{micron}"))

    for col in ops_row.index:
        if col in {"date"}:
            continue
        if any(col.startswith(f"{prefix}_") for prefix in micron_ops_suffixes):
            continue
        features[f"ops_{col}"] = _safe_numeric(ops_row[col])

    return features


def _signal_to_label(signal: str) -> int:
    normalized = str(signal).upper()
    if normalized == "BUY":
        return 2
    if normalized == "HOLD":
        return 1
    return 0


def _label_to_signal(label: int) -> str:
    if label == 2:
        return "BUY"
    if label == 1:
        return "HOLD"
    return "WAIT"


def build_training_dataset(
    market_features_csv: str,
    ops_features_csv: str,
    signals_csv: str,
) -> pd.DataFrame:
    market_df = pd.read_csv(market_features_csv, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    ops_df = pd.read_csv(ops_features_csv, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    signals_df = pd.read_csv(signals_csv, parse_dates=["date"]).sort_values(["date", "micron"]).reset_index(drop=True)

    market_by_date = market_df.set_index("date")
    ops_by_date = ops_df.set_index("date")

    rows: list[dict[str, Any]] = []
    for _, signal_row in signals_df.iterrows():
        date = pd.to_datetime(signal_row["date"], errors="coerce")
        micron = int(pd.to_numeric(pd.Series([signal_row["micron"]]), errors="coerce").iloc[0])
        if pd.isna(date):
            continue
        if date not in market_by_date.index or date not in ops_by_date.index:
            continue

        market_row = market_by_date.loc[date]
        ops_row = ops_by_date.loc[date]
        features = _features_for_micron(market_row=market_row, ops_row=ops_row, micron=micron)

        output = {
            "date": date.strftime("%Y-%m-%d"),
            "micron": micron,
            "signal": str(signal_row["signal"]),
            "signal_label": _signal_to_label(str(signal_row["signal"])),
            "confidence_pct": int(pd.to_numeric(pd.Series([signal_row["confidence_pct"]]), errors="coerce").fillna(50).iloc[0]),
            "total_score": float(pd.to_numeric(pd.Series([signal_row["total_score"]]), errors="coerce").fillna(0.0).iloc[0]),
        }
        output.update(features)
        rows.append(output)

    dataset = pd.DataFrame(rows).sort_values(["date", "micron"]).reset_index(drop=True)
    return dataset


def build_sft_jsonl(dataset: pd.DataFrame, train_ratio: float = 0.8) -> tuple[list[str], list[str]]:
    ordered = dataset.copy()
    ordered["date"] = pd.to_datetime(ordered["date"])
    ordered = ordered.sort_values("date").reset_index(drop=True)

    split_idx = int(len(ordered) * train_ratio)
    train_df = ordered.iloc[:split_idx].copy()
    valid_df = ordered.iloc[split_idx:].copy()

    feature_cols = [col for col in ordered.columns if col not in TARGET_COLS and col not in {"signal_label"}]

    def row_to_jsonl(row: pd.Series) -> str:
        features = {key: row[key] for key in feature_cols}
        features = {k: v for k, v in features.items() if pd.notna(v)}
        record = {
            "instruction": (
                "Eres WoolAdvisor-ML. Predice la senal objetivo (BUY/HOLD/WAIT) para este micronaje "
                "sin alterar los numeros de entrada."
            ),
            "input": json.dumps(features, ensure_ascii=False, sort_keys=True),
            "output": json.dumps(
                {
                    "signal": _label_to_signal(int(row["signal_label"])),
                    "confidence_pct": int(row["confidence_pct"]),
                    "total_score": round(float(row["total_score"]), 6),
                },
                ensure_ascii=False,
                sort_keys=True,
            ),
        }
        return json.dumps(record, ensure_ascii=False)

    train_jsonl = [row_to_jsonl(row) for _, row in train_df.iterrows()]
    valid_jsonl = [row_to_jsonl(row) for _, row in valid_df.iterrows()]
    return train_jsonl, valid_jsonl


def main() -> None:
    dataset = build_training_dataset(
        str(DEFAULT_MARKET_PATH),
        str(DEFAULT_OPS_PATH),
        str(DEFAULT_SIGNALS_PATH),
    )
    DEFAULT_TRAINING_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(DEFAULT_TRAINING_PATH, index=False)

    train_jsonl, valid_jsonl = build_sft_jsonl(dataset)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DEFAULT_SFT_TRAIN_PATH.write_text("\n".join(train_jsonl) + ("\n" if train_jsonl else ""), encoding="utf-8")
    DEFAULT_SFT_VALID_PATH.write_text("\n".join(valid_jsonl) + ("\n" if valid_jsonl else ""), encoding="utf-8")

    print(f"Dataset ML guardado en: {DEFAULT_TRAINING_PATH}")
    print(f"SFT train JSONL guardado en: {DEFAULT_SFT_TRAIN_PATH}")
    print(f"SFT valid JSONL guardado en: {DEFAULT_SFT_VALID_PATH}")


if __name__ == "__main__":
    main()

