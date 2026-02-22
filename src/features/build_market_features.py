"""
Construye features tecnicas de mercado sin leakage temporal.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MASTER_PATH = PROJECT_ROOT / "data" / "processed" / "master_weekly_usd.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "market_features.csv"
MICRONS = [17, 18, 19, 20, 21, 22, 23]


def _rolling_slope(values: np.ndarray) -> float:
    if np.isnan(values).any():
        return np.nan
    x = np.arange(len(values), dtype=float)
    return float(np.polyfit(x, values.astype(float), deg=1)[0])


def _rolling_percentile(values: np.ndarray) -> float:
    if len(values) == 0:
        return np.nan
    current = values[-1]
    if np.isnan(current):
        return np.nan
    valid = values[~np.isnan(values)]
    if len(valid) == 0:
        return np.nan
    return float((valid <= current).mean() * 100.0)


def _add_series_features(
    df: pd.DataFrame,
    prefix: str,
    price_col: str,
    return_col: str,
) -> None:
    price = df[price_col].astype(float)
    returns = df[return_col].astype(float)

    df[f"{prefix}_ema_4w"] = price.ewm(span=4, adjust=False, min_periods=4).mean()
    df[f"{prefix}_ema_12w"] = price.ewm(span=12, adjust=False, min_periods=12).mean()
    df[f"{prefix}_ema_cross"] = df[f"{prefix}_ema_4w"] / df[f"{prefix}_ema_12w"] - 1.0

    df[f"{prefix}_slope_4w"] = price.rolling(window=4, min_periods=4).apply(_rolling_slope, raw=True)
    df[f"{prefix}_accel_4w"] = df[f"{prefix}_slope_4w"] - df[f"{prefix}_slope_4w"].shift(4)

    df[f"{prefix}_vol_8w"] = returns.rolling(window=8, min_periods=8).std()
    rolling_max = price.rolling(window=8, min_periods=8).max()
    rolling_min = price.rolling(window=8, min_periods=8).min()
    rolling_mean = price.rolling(window=8, min_periods=8).mean()
    df[f"{prefix}_range_8w"] = (rolling_max - rolling_min) / rolling_mean
    df[f"{prefix}_shock_flag"] = (returns.abs() > 2.0 * df[f"{prefix}_vol_8w"]).astype("Int64")

    df[f"{prefix}_pctl_156w"] = price.rolling(window=156, min_periods=1).apply(_rolling_percentile, raw=True)
    mean_52 = price.rolling(window=52, min_periods=52).mean()
    std_52 = price.rolling(window=52, min_periods=52).std()
    df[f"{prefix}_zscore_52w"] = (price - mean_52) / std_52


def build_market_features(master_csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(master_csv_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    for micron in MICRONS:
        prefix = f"mic_{micron}"
        _add_series_features(
            df=df,
            prefix=prefix,
            price_col=f"{prefix}_usd",
            return_col=f"{prefix}_usd_pct_chg",
        )

    _add_series_features(
        df=df,
        prefix="emi_usd",
        price_col="emi_usd",
        return_col="emi_usd_pct_chg",
    )

    df["spread_fine_coarse"] = df["mic_18_usd"] / df["mic_22_usd"]
    df["spread_slope_8w"] = df["spread_fine_coarse"].rolling(window=8, min_periods=8).apply(
        _rolling_slope, raw=True
    )

    audusd = df["audusd"].astype(float)
    audusd_ret = audusd.pct_change(fill_method=None)
    df["audusd_ema_12w"] = audusd.ewm(span=12, adjust=False, min_periods=12).mean()
    df["audusd_momentum"] = audusd / df["audusd_ema_12w"] - 1.0
    df["audusd_vol_8w"] = audusd_ret.rolling(window=8, min_periods=8).std()

    return df


def main() -> None:
    market_df = build_market_features(str(DEFAULT_MASTER_PATH))
    DEFAULT_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    market_df.to_csv(DEFAULT_OUTPUT_PATH, index=False, date_format="%Y-%m-%d")
    print(f"Market features guardado en: {DEFAULT_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
