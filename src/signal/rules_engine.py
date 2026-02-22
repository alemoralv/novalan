"""
Motor de reglas para generar senales BUY/HOLD/WAIT por micronaje.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MARKET_PATH = PROJECT_ROOT / "data" / "processed" / "market_features.csv"
DEFAULT_OPS_PATH = PROJECT_ROOT / "data" / "processed" / "ops_features.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "signals.csv"
DEFAULT_RULES_CONFIG_PATH = PROJECT_ROOT / "config" / "rules.yaml"


def load_rules_config() -> dict:
    with DEFAULT_RULES_CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _clip(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return float(max(low, min(high, value)))


def _to_float(value: object) -> float:
    parsed = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return float(parsed) if pd.notna(parsed) else np.nan


def _expanding_percentile(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    out = np.full(len(values), np.nan, dtype=float)
    for idx, current in enumerate(values):
        if np.isnan(current):
            continue
        hist = values[: idx + 1]
        hist = hist[~np.isnan(hist)]
        if len(hist) == 0:
            continue
        out[idx] = (hist <= current).mean() * 100.0
    return pd.Series(out, index=series.index, dtype=float)


class RulesEngine:
    def __init__(self, config: dict):
        self.config = config
        self.weights = config["weights"]
        self.buy_score = float(config["thresholds"]["buy_score"])
        self.wait_score = float(config["thresholds"]["wait_score"])

    @staticmethod
    def _trend_score(market_row: pd.Series, micron: int) -> tuple[float, str]:
        ema_cross = _to_float(market_row.get(f"mic_{micron}_ema_cross"))
        accel = _to_float(market_row.get(f"mic_{micron}_accel_4w"))
        if pd.isna(ema_cross):
            return 0.50, "Sin dato de EMA cross; tendencia neutral por falta de informacion."

        if ema_cross < -0.03:
            score = 0.85
            trend_txt = "bajista fuerte"
        elif ema_cross < 0:
            score = 0.65
            trend_txt = "bajista suave"
        elif ema_cross < 0.02:
            score = 0.40
            trend_txt = "alcista suave"
        elif ema_cross <= 0.05:
            score = 0.25
            trend_txt = "alcista moderada"
        else:
            score = 0.10
            trend_txt = "alcista fuerte"

        if pd.notna(accel) and accel < 0:
            score = _clip(score + 0.10)
            accel_txt = "desacelerando favorablemente"
        elif pd.notna(accel) and accel > 0:
            score = _clip(score - 0.05)
            accel_txt = "acelerando en contra"
        else:
            accel_txt = "sin señal clara de aceleracion"

        reason = f"Tendencia {trend_txt} (EMA cross {ema_cross:.2%}), con movimiento {accel_txt}."
        return score, reason

    @staticmethod
    def _volatility_score(market_row: pd.Series, micron: int) -> tuple[float, str]:
        shock = _to_float(market_row.get(f"mic_{micron}_shock_flag"))
        vol_pctl = _to_float(market_row.get(f"mic_{micron}_vol_8w_pctl"))
        if pd.isna(vol_pctl):
            vol_pctl = 50.0

        if shock == 1:
            return 0.15, "Shock activo en volatilidad; se prioriza esperar mayor estabilidad."

        if vol_pctl < 25:
            score = 0.70
            lvl_txt = "baja"
        elif vol_pctl < 50:
            score = 0.55
            lvl_txt = "media-baja"
        elif vol_pctl < 75:
            score = 0.40
            lvl_txt = "media-alta"
        else:
            score = 0.25
            lvl_txt = "alta"
        reason = f"Volatilidad {lvl_txt} (percentil {vol_pctl:.1f}) sin shock activo."
        return score, reason

    @staticmethod
    def _relative_value_score(market_row: pd.Series, micron: int) -> tuple[float, str]:
        pctl = _to_float(market_row.get(f"mic_{micron}_pctl_156w"))
        if pd.isna(pctl):
            return 0.50, "Sin percentil historico disponible; valor relativo neutral."
        if pctl < 15:
            score = 0.95
            zone = "muy barato"
        elif pctl < 30:
            score = 0.80
            zone = "barato"
        elif pctl < 50:
            score = 0.55
            zone = "atractivo"
        elif pctl < 70:
            score = 0.35
            zone = "neutral-caro"
        elif pctl <= 85:
            score = 0.20
            zone = "caro"
        else:
            score = 0.05
            zone = "muy caro"
        return score, f"Precio en percentil {pctl:.1f}, zona {zone} frente a 156 semanas."

    @staticmethod
    def _quality_spread_score(market_row: pd.Series, micron: int) -> tuple[float, str]:
        slope = _to_float(market_row.get("spread_slope_8w"))
        if pd.isna(slope):
            return 0.50, "Sin dato de pendiente de spread fino/grueso; lectura neutral."
        if micron <= 19:
            if slope < 0:
                return 0.75, f"Finos abaratandose relativo a gruesos (slope {slope:.4f})."
            return 0.30, f"Finos encareciendose relativo a gruesos (slope {slope:.4f})."
        if micron >= 22:
            if slope > 0:
                return 0.70, f"Gruesos abaratandose relativo (slope {slope:.4f})."
            return 0.35, f"Gruesos encareciendose relativo (slope {slope:.4f})."
        return 0.50, f"Micronaje intermedio con spread {slope:.4f}; sesgo neutral."

    @staticmethod
    def _fx_score(market_row: pd.Series) -> tuple[float, str]:
        momentum = _to_float(market_row.get("audusd_momentum"))
        if pd.isna(momentum):
            return 0.50, "Sin señal de AUD/USD; impacto cambiario neutral."
        if momentum < -0.03:
            score = 0.85
            txt = "AUD debilitandose fuerte, mejora poder de compra en USD"
        elif momentum < -0.01:
            score = 0.70
            txt = "AUD debilitandose moderado"
        elif momentum <= 0.01:
            score = 0.50
            txt = "AUD/USD estable"
        elif momentum <= 0.03:
            score = 0.30
            txt = "AUD fortaleciendose moderado"
        else:
            score = 0.15
            txt = "AUD fortaleciendose fuerte, encarece compras en USD"
        return score, f"{txt} (momentum {momentum:.2%})."

    @staticmethod
    def _inventory_urgency_score(ops_row: pd.Series, micron: int) -> tuple[float, str]:
        consumption = _to_float(ops_row.get(f"rolling_monthly_consumption_{micron}"))
        months = _to_float(ops_row.get(f"months_since_last_purchase_{micron}"))
        if pd.isna(consumption) or consumption <= 0:
            return 0.50, "Sin consumo reciente confiable; urgencia de inventario neutral."
        if pd.isna(months):
            return 0.60, f"Consumo mensual {consumption:.0f} kg sin compra previa clara; sesgo a cubrir."
        if months > 3:
            score = 0.95
            urgency = "urgencia alta"
        elif months >= 2:
            score = 0.75
            urgency = "urgencia media-alta"
        elif months >= 1:
            score = 0.50
            urgency = "urgencia media"
        else:
            score = 0.25
            urgency = "urgencia baja"
        reason = f"{urgency}: {months:.2f} meses sin comprar, consumo mensual estimado {consumption:.0f} kg."
        return score, reason

    @staticmethod
    def _supplier_premium_score(ops_row: pd.Series, micron: int) -> tuple[float, str]:
        premium = _to_float(ops_row.get(f"weekly_avg_premium_{micron}"))
        if pd.isna(premium):
            return 0.50, "Sin premium reciente de proveedores; evaluacion neutral."
        if premium < -200:
            score = 0.80
            txt = "canal de compra con descuento relevante"
        elif premium < 0:
            score = 0.60
            txt = "canal con leve descuento"
        elif premium <= 200:
            score = 0.40
            txt = "canal cerca de paridad"
        else:
            score = 0.20
            txt = "canal caro versus mercado"
        return score, f"Premium reciente {premium:.1f} bps, {txt}."

    def score_week(self, market_row: pd.Series, ops_row: pd.Series, micron: int) -> dict:
        scorer_outputs = {
            "trend": self._trend_score(market_row, micron),
            "volatility": self._volatility_score(market_row, micron),
            "relative_value": self._relative_value_score(market_row, micron),
            "quality_spread": self._quality_spread_score(market_row, micron),
            "fx": self._fx_score(market_row),
            "inventory_urgency": self._inventory_urgency_score(ops_row, micron),
            "supplier_premium": self._supplier_premium_score(ops_row, micron),
        }

        scores: dict[str, dict] = {}
        total_score = 0.0
        raw_values = []
        for name, (value, reason) in scorer_outputs.items():
            value = _clip(float(value))
            weight = float(self.weights[name])
            weighted = value * weight
            scores[name] = {
                "value": value,
                "weight": weight,
                "weighted": weighted,
                "reason": reason,
            }
            total_score += weighted
            raw_values.append(value)

        total_score = _clip(total_score)
        if total_score >= self.buy_score:
            signal = "BUY"
        elif total_score >= self.wait_score:
            signal = "HOLD"
        else:
            signal = "WAIT"

        distance = min(abs(total_score - self.buy_score), abs(total_score - self.wait_score))
        bonus_distance = int(distance / 0.05) * 10
        consensus_bonus = 10 if all(v > 0.5 for v in raw_values) or all(v < 0.5 for v in raw_values) else 0
        conflict_penalty = -15 if (max(raw_values) - min(raw_values) > 0.6) else 0
        confidence_pct = int(np.clip(50 + bonus_distance + consensus_bonus + conflict_penalty, 30, 95))

        top_factors = sorted(scores.items(), key=lambda item: item[1]["weighted"], reverse=True)[:2]
        key_factors = [f"{name}: {payload['reason']}" for name, payload in top_factors]

        return {
            "date": pd.to_datetime(market_row["date"]).strftime("%Y-%m-%d"),
            "micron": int(micron),
            "signal": signal,
            "confidence_pct": confidence_pct,
            "total_score": round(total_score, 6),
            "scores": scores,
            "key_factors": key_factors,
        }

    @staticmethod
    def _target_microns_from_market(market_df: pd.DataFrame) -> list[int]:
        microns: set[int] = set()
        pattern = re.compile(r"^mic_(\d+)_pctl_156w$")
        for column in market_df.columns:
            match = pattern.match(column)
            if match:
                microns.add(int(match.group(1)))
        return sorted(microns)

    def run_all(self, market_features_csv: str, ops_features_csv: str) -> pd.DataFrame:
        market_df = pd.read_csv(market_features_csv, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
        ops_df = pd.read_csv(ops_features_csv, parse_dates=["date"]).sort_values("date").reset_index(drop=True)

        target_microns = self._target_microns_from_market(market_df)
        ops_by_date = ops_df.set_index("date")

        for micron in target_microns:
            pctl_col = f"mic_{micron}_vol_8w_pctl"
            if pctl_col not in market_df.columns and f"mic_{micron}_vol_8w" in market_df.columns:
                market_df[pctl_col] = _expanding_percentile(market_df[f"mic_{micron}_vol_8w"])

        rows = []
        for _, market_row in market_df.iterrows():
            date = market_row["date"]
            ops_row = ops_by_date.loc[date] if date in ops_by_date.index else pd.Series(dtype=float)
            for micron in target_microns:
                result = self.score_week(market_row=market_row, ops_row=ops_row, micron=micron)
                scores = result["scores"]
                rows.append(
                    {
                        "date": result["date"],
                        "micron": micron,
                        "signal": result["signal"],
                        "confidence_pct": result["confidence_pct"],
                        "total_score": result["total_score"],
                        "trend_score": scores["trend"]["value"],
                        "volatility_score": scores["volatility"]["value"],
                        "relative_value_score": scores["relative_value"]["value"],
                        "quality_spread_score": scores["quality_spread"]["value"],
                        "fx_score": scores["fx"]["value"],
                        "inventory_urgency_score": scores["inventory_urgency"]["value"],
                        "supplier_premium_score": scores["supplier_premium"]["value"],
                        "key_factors_json": json.dumps(result["key_factors"], ensure_ascii=False, sort_keys=True),
                    }
                )

        signals_df = pd.DataFrame(rows)
        signals_df = signals_df.sort_values(["date", "micron"]).reset_index(drop=True)
        return signals_df


def main() -> None:
    config = load_rules_config()
    engine = RulesEngine(config)
    signals_df = engine.run_all(str(DEFAULT_MARKET_PATH), str(DEFAULT_OPS_PATH))
    DEFAULT_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    signals_df.to_csv(DEFAULT_OUTPUT_PATH, index=False)
    print(f"Signals guardado en: {DEFAULT_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
