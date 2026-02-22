"""
Genera features operativas semanales alineadas a mercado y sin leakage.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OPS_PATH = PROJECT_ROOT / "data" / "processed" / "ops_purchases.csv"
DEFAULT_MARKET_PATH = PROJECT_ROOT / "data" / "processed" / "market_features.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "ops_features.csv"
DEFAULT_PURCHASE_ANALYSIS_PATH = PROJECT_ROOT / "data" / "processed" / "purchase_analysis.csv"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "project.yaml"
MONTH_DAYS = 30.4375
YEAR_DAYS = 365
QUARTER_DAYS = 91


def load_project_config() -> dict:
    with DEFAULT_CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _target_microns(config: dict) -> list[int]:
    if "market" in config and "target_microns" in config["market"]:
        return [int(value) for value in config["market"]["target_microns"]]
    if "target_microns" in config:
        return [int(value) for value in config["target_microns"]]
    raise KeyError("No se encontro target_microns en config.")


def _normalize_bucket(value: object) -> float:
    bucket = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return float(bucket) if pd.notna(bucket) else np.nan


def _build_purchase_analysis(
    ops_df: pd.DataFrame,
    market_df: pd.DataFrame,
    target_microns: list[int],
) -> pd.DataFrame:
    price_cols = [f"mic_{mic}_usd" for mic in target_microns if f"mic_{mic}_usd" in market_df.columns]
    market_lookup = market_df[["date", *price_cols]].rename(columns={"date": "market_date"})

    purchases = ops_df.copy()
    purchases["date"] = pd.to_datetime(purchases["date"], errors="coerce")
    purchases["micron_bucket"] = purchases["micron_bucket"].map(_normalize_bucket)
    purchases = purchases.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    purchases["purchase_row_id"] = np.arange(len(purchases))

    analysis = pd.merge_asof(
        purchases,
        market_lookup.sort_values("market_date"),
        left_on="date",
        right_on="market_date",
        direction="backward",
    )

    def market_price_from_bucket(row: pd.Series) -> float:
        bucket = row["micron_bucket"]
        if pd.isna(bucket):
            return np.nan
        col = f"mic_{int(bucket)}_usd"
        if col not in analysis.columns:
            return np.nan
        value = pd.to_numeric(pd.Series([row[col]]), errors="coerce").iloc[0]
        if pd.isna(value) or value <= 0:
            return np.nan
        return float(value)

    analysis["market_price_at_purchase"] = analysis.apply(market_price_from_bucket, axis=1)
    analysis["premium_bps_raw"] = (
        (pd.to_numeric(analysis["precio_usd_kg"], errors="coerce") / analysis["market_price_at_purchase"] - 1.0) * 10000.0
    )
    # Winsorizacion ligera para evitar que outliers de especificacion contaminen features downstream.
    analysis["premium_bps"] = analysis["premium_bps_raw"].clip(lower=-1500.0, upper=1500.0)
    return analysis


def _weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    mask = values.notna() & weights.notna() & (weights > 0)
    if not mask.any():
        return np.nan
    return float(np.average(values.loc[mask], weights=weights.loc[mask]))


def _monthly_consumption_window(purchases_mic: pd.DataFrame, end_date: pd.Timestamp) -> float:
    start_date = end_date - pd.Timedelta(days=YEAR_DAYS)
    window = purchases_mic[(purchases_mic["date"] <= end_date) & (purchases_mic["date"] > start_date)]
    if window.empty:
        return 0.0
    return float(window["kilos_contrato"].sum() / 12.0)


def _months_since_last_purchase(purchases_mic: pd.DataFrame, end_date: pd.Timestamp) -> float:
    history = purchases_mic[purchases_mic["date"] <= end_date]
    if history.empty:
        return np.nan
    last_date = history["date"].max()
    return float((end_date - last_date).days / MONTH_DAYS)


def _purchase_frequency_quarterly(purchases_mic: pd.DataFrame, end_date: pd.Timestamp) -> float:
    start_date = end_date - pd.Timedelta(days=QUARTER_DAYS)
    window = purchases_mic[(purchases_mic["date"] <= end_date) & (purchases_mic["date"] > start_date)]
    return float(len(window))


def _rolling_lead_time(last_purchases: pd.DataFrame) -> float:
    valid = pd.to_numeric(last_purchases["lead_time_days"], errors="coerce").dropna()
    if valid.empty:
        return np.nan
    return float(valid.tail(20).mean())


def _lead_time_trend(weekly_lead: pd.Series, dates: pd.Series) -> pd.Series:
    values = []
    for date, current in zip(dates, weekly_lead, strict=False):
        if pd.isna(current):
            values.append(np.nan)
            continue
        ref_date = date - pd.Timedelta(days=YEAR_DAYS)
        idx = dates.searchsorted(ref_date, side="right") - 1
        if idx < 0:
            values.append(np.nan)
            continue
        reference = weekly_lead.iloc[idx]
        values.append(float(current - reference) if pd.notna(reference) else np.nan)
    return pd.Series(values, index=weekly_lead.index, dtype=float)


def _rolling_hhi(purchases: pd.DataFrame, end_date: pd.Timestamp) -> float:
    start_date = end_date - pd.Timedelta(days=YEAR_DAYS)
    window = purchases[(purchases["date"] <= end_date) & (purchases["date"] > start_date)].copy()
    window["kilos_contrato"] = pd.to_numeric(window["kilos_contrato"], errors="coerce")
    window = window[window["kilos_contrato"].notna() & (window["kilos_contrato"] > 0)]
    window["proveedor"] = window["proveedor"].fillna("").astype(str).str.strip()
    window = window[window["proveedor"] != ""]
    if window.empty:
        return np.nan

    kilos_by_supplier = window.groupby("proveedor", as_index=False)["kilos_contrato"].sum()
    total_kilos = kilos_by_supplier["kilos_contrato"].sum()
    if total_kilos <= 0:
        return np.nan
    shares = kilos_by_supplier["kilos_contrato"] / total_kilos
    return float((shares**2).sum())


def build_ops_features(ops_csv: str, market_features_csv: str, config: dict) -> pd.DataFrame:
    target_microns = _target_microns(config)
    market_df = pd.read_csv(market_features_csv, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    purchase_df = pd.read_csv(
        ops_csv,
        parse_dates=["date", "fecha_embarque", "fecha_llegada"],
    ).sort_values("date")

    purchase_analysis = _build_purchase_analysis(purchase_df, market_df, target_microns)
    output_cols = list(purchase_df.columns) + ["market_date", "market_price_at_purchase", "premium_bps_raw", "premium_bps"]
    purchase_analysis = purchase_analysis[output_cols]

    # Para features semanales, cada compra se asigna a la siguiente fecha de mercado (forward),
    # garantizando que en semana t solo se usen compras con date <= t.
    market_dates = market_df[["date"]].rename(columns={"date": "feature_week_date"})
    purchases_for_agg = pd.merge_asof(
        purchase_analysis.sort_values("date"),
        market_dates.sort_values("feature_week_date"),
        left_on="date",
        right_on="feature_week_date",
        direction="forward",
    )
    purchases_for_agg = purchases_for_agg.dropna(subset=["feature_week_date", "micron_bucket"]).copy()
    purchases_for_agg["micron_bucket"] = purchases_for_agg["micron_bucket"].astype(int)

    weekly_group = (
        purchases_for_agg.groupby(["feature_week_date", "micron_bucket"], as_index=False)
        .agg(
            weekly_kg=("kilos_contrato", "sum"),
            weekly_purchases=("contrato", lambda s: s.nunique(dropna=True) if s.notna().any() else len(s)),
            weekly_avg_premium=("premium_bps", lambda s: _weighted_mean(s, purchases_for_agg.loc[s.index, "kilos_contrato"])),
        )
        .rename(columns={"feature_week_date": "date"})
    )

    ops_features = market_df[["date"]].copy()
    for mic in target_microns:
        weekly_mic = weekly_group[weekly_group["micron_bucket"] == mic].set_index("date")
        ops_features[f"weekly_kg_{mic}"] = (
            ops_features["date"].map(weekly_mic["weekly_kg"]) if "weekly_kg" in weekly_mic else np.nan
        )
        ops_features[f"weekly_purchases_{mic}"] = (
            ops_features["date"].map(weekly_mic["weekly_purchases"]) if "weekly_purchases" in weekly_mic else np.nan
        )
        ops_features[f"weekly_avg_premium_{mic}"] = (
            ops_features["date"].map(weekly_mic["weekly_avg_premium"]) if "weekly_avg_premium" in weekly_mic else np.nan
        )
        ops_features[f"weekly_kg_{mic}"] = ops_features[f"weekly_kg_{mic}"].fillna(0.0).astype(float)
        ops_features[f"weekly_purchases_{mic}"] = ops_features[f"weekly_purchases_{mic}"].fillna(0.0).astype(float)
        no_kg_mask = ops_features[f"weekly_kg_{mic}"] == 0.0
        ops_features.loc[no_kg_mask, f"weekly_purchases_{mic}"] = 0.0

    purchases_for_windows = purchases_for_agg.copy()
    purchases_for_windows["kilos_contrato"] = pd.to_numeric(purchases_for_windows["kilos_contrato"], errors="coerce").fillna(0.0)
    purchases_for_windows["lead_time_days"] = pd.to_numeric(purchases_for_windows["lead_time_days"], errors="coerce")

    # Rolling por micronaje sin leakage (solo date <= t).
    for mic in target_microns:
        mic_purchases = purchases_for_windows[purchases_for_windows["micron_bucket"] == mic].copy()
        mic_purchases = mic_purchases.sort_values("date")
        rolling_monthly = []
        months_since = []
        quarterly_freq = []
        for date in ops_features["date"]:
            rolling_monthly.append(_monthly_consumption_window(mic_purchases, date))
            months_since.append(_months_since_last_purchase(mic_purchases, date))
            quarterly_freq.append(_purchase_frequency_quarterly(mic_purchases, date))

        ops_features[f"rolling_monthly_consumption_{mic}"] = rolling_monthly
        ops_features[f"months_since_last_purchase_{mic}"] = months_since
        ops_features[f"purchase_frequency_quarterly_{mic}"] = quarterly_freq

    # Lead time rolling global.
    lead_avg = []
    for date in ops_features["date"]:
        history = purchases_for_windows[purchases_for_windows["date"] <= date]
        lead_avg.append(_rolling_lead_time(history))
    ops_features["avg_lead_time_days"] = pd.Series(lead_avg, dtype=float)
    ops_features["lead_time_trend"] = _lead_time_trend(ops_features["avg_lead_time_days"], ops_features["date"])

    # Concentracion proveedores rolling 12m.
    ops_features["herfindahl_supplier"] = ops_features["date"].map(
        lambda current_date: _rolling_hhi(purchases_for_windows, current_date)
    )

    purchase_analysis_out = DEFAULT_PURCHASE_ANALYSIS_PATH
    purchase_analysis_out.parent.mkdir(parents=True, exist_ok=True)
    purchase_analysis.to_csv(purchase_analysis_out, index=False, date_format="%Y-%m-%d")

    return ops_features


def main() -> None:
    config = load_project_config()
    ops_features = build_ops_features(str(DEFAULT_OPS_PATH), str(DEFAULT_MARKET_PATH), config)
    DEFAULT_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ops_features.to_csv(DEFAULT_OUTPUT_PATH, index=False, date_format="%Y-%m-%d")
    print(f"Ops features guardado en: {DEFAULT_OUTPUT_PATH}")
    print(f"Purchase analysis guardado en: {DEFAULT_PURCHASE_ANALYSIS_PATH}")


if __name__ == "__main__":
    main()
