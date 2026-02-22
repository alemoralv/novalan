"""
Convierte senales del motor de reglas en una asignacion de kilos por micronaje.
"""

from __future__ import annotations

import re
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd


MICRON_REGEX = re.compile(r"(\d+\.?\d*)\s*MIC", flags=re.IGNORECASE)
DEBUG_LOG_PATH = Path(__file__).resolve().parents[2] / ".cursor" / "debug.log"


def _debug_log(run_id: str, hypothesis_id: str, location: str, message: str, data: dict) -> None:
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


def _to_float(value: object) -> float:
    parsed = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return float(parsed) if pd.notna(parsed) else np.nan


def _coerce_micron(value: object) -> int | None:
    micron = _to_float(value)
    if pd.isna(micron):
        return None
    return int(np.floor(micron + 0.5))


def _extract_pending_micron(description: object) -> int | None:
    if pd.isna(description):
        return None
    match = MICRON_REGEX.search(str(description))
    if not match:
        return None
    return _coerce_micron(match.group(1))


def _urgency_label(coverage_weeks: float) -> str:
    if coverage_weeks < 4:
        return "CRITICAL"
    if coverage_weeks < 8:
        return "HIGH"
    if coverage_weeks <= 12:
        return "MODERATE"
    return "LOW"


class Allocator:
    def __init__(self, config: dict):
        self.config = config
        self.coverage_target_weeks = float(config.get("coverage_target_weeks", 10))
        self.lot_size_kg = float(config.get("lot_size_kg", 22000))

    @staticmethod
    def _global_weekly_consumption(ops_row: pd.Series) -> float:
        monthly = []
        for column, value in ops_row.items():
            if not str(column).startswith("rolling_monthly_consumption_"):
                continue
            numeric = _to_float(value)
            if pd.notna(numeric) and numeric > 0:
                monthly.append(numeric)
        if not monthly:
            return 0.0
        return float(np.mean(monthly) / 4.33)

    def _weekly_consumption(self, ops_row: pd.Series, micron: int, global_weekly: float) -> float:
        monthly = _to_float(ops_row.get(f"rolling_monthly_consumption_{micron}"))
        if pd.isna(monthly) or monthly <= 0:
            return max(0.0, global_weekly)
        return float(monthly / 4.33)

    def _estimate_stock_kg(self, ops_row: pd.Series, micron: int, weekly_consumption: float) -> float:
        if weekly_consumption <= 0:
            return 0.0

        months_since = _to_float(ops_row.get(f"months_since_last_purchase_{micron}"))
        if pd.isna(months_since):
            return 0.0
        if months_since > 3:
            return 0.0
        if months_since >= 1:
            return 0.0

        elapsed_weeks = months_since * 4.33
        covered_weeks_after_elapsed = max(0.0, (self.lot_size_kg / weekly_consumption) - elapsed_weeks)
        return float(covered_weeks_after_elapsed * weekly_consumption)

    @staticmethod
    def _pending_kg_for_micron(pending: pd.DataFrame, micron: int, current_date: pd.Timestamp) -> float:
        if pending is None or pending.empty:
            return 0.0

        pending_df = pending.copy()
        pending_df["date"] = pd.to_datetime(pending_df.get("date"), errors="coerce")
        pending_df["fecha_estimada_embarque"] = pd.to_datetime(
            pending_df.get("fecha_estimada_embarque"), errors="coerce"
        )
        pending_df["kilos"] = pd.to_numeric(pending_df.get("kilos"), errors="coerce")
        pending_df["parsed_micron"] = pending_df.get("descripcion", pd.Series(dtype=object)).map(_extract_pending_micron)

        known_by_date = pending_df["date"].isna() | (pending_df["date"] <= current_date)
        not_arrived = pending_df["fecha_estimada_embarque"].isna() | (
            pending_df["fecha_estimada_embarque"] >= current_date
        )
        matches = pending_df["parsed_micron"] == micron

        return float(pending_df.loc[known_by_date & not_arrived & matches, "kilos"].fillna(0.0).sum())

    def allocate(
        self,
        signals: list[dict],
        ops_row: pd.Series,
        pending: pd.DataFrame,
        market_row: pd.Series,
    ) -> dict:
        run_id = f"allocator-{int(datetime.now(UTC).timestamp() * 1000)}"
        current_date = pd.to_datetime(market_row.get("date"), errors="coerce")
        if pd.isna(current_date):
            current_date = pd.Timestamp.utcnow()

        global_weekly = self._global_weekly_consumption(ops_row)
        allocations = []
        skipped = []

        for signal_row in signals:
            micron = _coerce_micron(signal_row.get("micron"))
            if micron is None:
                continue

            signal = str(signal_row.get("signal", "WAIT")).upper()
            value_score = float(np.clip(_to_float(signal_row.get("total_score")), 0.0, 1.0))
            if pd.isna(value_score):
                value_score = 0.0

            weekly_consumption = self._weekly_consumption(ops_row, micron, global_weekly)
            stock_kg = self._estimate_stock_kg(ops_row, micron, weekly_consumption)
            pending_kg = self._pending_kg_for_micron(pending, micron, current_date)

            if weekly_consumption > 0:
                coverage_current = stock_kg / weekly_consumption
                coverage_with_pending = (stock_kg + pending_kg) / weekly_consumption
            else:
                coverage_current = np.inf
                coverage_with_pending = np.inf

            gap_weeks = max(0.0, self.coverage_target_weeks - coverage_with_pending)
            urgency_score = float(min(1.0, gap_weeks / self.coverage_target_weeks)) if self.coverage_target_weeks > 0 else 0.0
            priority = (0.6 * urgency_score) + (0.4 * value_score)

            recommended_kg = 0
            raw_kg = max(0.0, gap_weeks * weekly_consumption)
            if signal == "BUY" and gap_weeks > 0:
                lots = int(np.round(raw_kg / self.lot_size_kg)) if self.lot_size_kg > 0 else 0
                recommended_kg = int(max(0, lots) * self.lot_size_kg)
                if recommended_kg == 0 and urgency_score > 0.7:
                    recommended_kg = int(self.lot_size_kg)
            # region agent log
            _debug_log(
                run_id=run_id,
                hypothesis_id="H3",
                location="src/signal/allocator.py:allocate",
                message="Allocator decision row",
                data={
                    "micron": micron,
                    "signal": signal,
                    "weekly_consumption": round(float(weekly_consumption), 4),
                    "coverage_with_pending": None
                    if not np.isfinite(coverage_with_pending)
                    else round(float(coverage_with_pending), 4),
                    "gap_weeks": round(float(gap_weeks), 4),
                    "raw_kg": round(float(raw_kg), 4),
                    "urgency_score": round(float(urgency_score), 6),
                    "value_score": round(float(value_score), 6),
                    "lot_size_kg": round(float(self.lot_size_kg), 4),
                    "recommended_kg": int(recommended_kg),
                },
            )
            # endregion

            unit_price = _to_float(market_row.get(f"mic_{micron}_usd"))
            estimated_cost = float(recommended_kg * unit_price) if pd.notna(unit_price) else 0.0

            coverage_after_purchase = (
                coverage_with_pending + (recommended_kg / weekly_consumption) if weekly_consumption > 0 else np.inf
            )

            reasoning = (
                f"Mic {micron}: cobertura actual {coverage_current:.1f} sem, "
                f"cobertura con pendientes {coverage_with_pending:.1f} sem, "
                f"gap {gap_weeks:.1f} sem."
            )

            item = {
                "micron": micron,
                "signal": signal,
                "priority": round(priority, 6),
                "urgency_score": round(urgency_score, 6),
                "value_score": round(value_score, 6),
                "recommended_kg": int(recommended_kg),
                "urgency_label": _urgency_label(float(coverage_current if np.isfinite(coverage_current) else 9999)),
                "coverage_current_weeks": round(float(coverage_current), 4) if np.isfinite(coverage_current) else None,
                "coverage_after_purchase_weeks": (
                    round(float(coverage_after_purchase), 4) if np.isfinite(coverage_after_purchase) else None
                ),
                "estimated_cost_usd": round(estimated_cost, 2),
                "reasoning": reasoning,
            }

            if signal == "BUY":
                allocations.append(item)
            else:
                skipped.append(
                    {
                        "micron": micron,
                        "reason": f"Signal {signal}, cobertura {coverage_with_pending:.1f} semanas."
                        if np.isfinite(coverage_with_pending)
                        else f"Signal {signal}, cobertura no disponible.",
                    }
                )
                item["recommended_kg"] = 0
                item["estimated_cost_usd"] = 0.0
                item["priority"] = round(0.4 * value_score, 6)
                allocations.append(item)

        allocations.sort(key=lambda row: row["priority"], reverse=True)

        total_recommended_kg = int(sum(row["recommended_kg"] for row in allocations if row["signal"] == "BUY"))
        total_estimated_cost_usd = round(
            float(sum(row["estimated_cost_usd"] for row in allocations if row["signal"] == "BUY")), 2
        )
        global_signal = "BUY" if any(row["signal"] == "BUY" for row in allocations) else "WAIT"
        # region agent log
        _debug_log(
            run_id=run_id,
            hypothesis_id="H4",
            location="src/signal/allocator.py:allocate",
            message="Allocator summary",
            data={
                "rows": int(len(allocations)),
                "buy_rows": int(sum(1 for row in allocations if row["signal"] == "BUY")),
                "total_recommended_kg": int(total_recommended_kg),
                "global_signal": global_signal,
            },
        )
        # endregion

        return {
            "date": current_date.strftime("%Y-%m-%d"),
            "global_signal": global_signal,
            "allocations": allocations,
            "total_recommended_kg": total_recommended_kg,
            "total_estimated_cost_usd": total_estimated_cost_usd,
            "microns_skipped": skipped,
        }


def main() -> None:
    print("Allocator listo. Usar class Allocator para asignacion por micronaje.")


if __name__ == "__main__":
    main()
