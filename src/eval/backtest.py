"""
Backtest economico para comparar WoolAdvisor contra baselines.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "data" / "output"

DEFAULT_SIGNALS_PATH = PROCESSED_DIR / "signals.csv"
DEFAULT_MARKET_PATH = PROCESSED_DIR / "market_features.csv"
DEFAULT_PURCHASES_PATH = PROCESSED_DIR / "ops_purchases.csv"
DEFAULT_BACKTEST_CONFIG_PATH = PROJECT_ROOT / "config" / "backtest.yaml"

DEFAULT_RESULTS_JSON_PATH = OUTPUT_DIR / "backtest_results.json"
DEFAULT_DETAIL_CSV_PATH = OUTPUT_DIR / "backtest_detail.csv"


def load_backtest_config() -> dict:
    with DEFAULT_BACKTEST_CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


@dataclass
class BacktestRunResult:
    results: dict
    detail: pd.DataFrame


class BacktestSimulator:
    def __init__(self, config: dict):
        self.config = config
        self.holdout_weeks = int(config.get("holdout_weeks", 52))
        self.lot_size_kg = float(config.get("lot_size_kg", 22000))

    @staticmethod
    def _target_microns(signals_df: pd.DataFrame) -> list[int]:
        microns = pd.to_numeric(signals_df["micron"], errors="coerce").dropna().astype(int)
        return sorted(microns.unique().tolist())

    @staticmethod
    def _price_col_for_micron(micron: int) -> str:
        return f"mic_{int(micron)}_usd"

    def _build_test_period(self, market_df: pd.DataFrame) -> pd.DataFrame:
        ordered = market_df.sort_values("date").reset_index(drop=True)
        return ordered.tail(self.holdout_weeks).copy().reset_index(drop=True)

    @staticmethod
    def _safe_weighted_avg(cost: float, kilos: float) -> float | None:
        if kilos <= 0:
            return None
        return float(cost / kilos)

    @staticmethod
    def _cost_delta(value: float | None, base: float | None) -> float | None:
        if value is None or base in (None, 0):
            return None
        return float((value - base) / base)

    def _simulate_wooladvisor(
        self,
        signals_df: pd.DataFrame,
        test_period: pd.DataFrame,
        target_microns: list[int],
    ) -> pd.DataFrame:
        period_dates = set(test_period["date"].dt.normalize())
        market_price_cols = ["date"] + [self._price_col_for_micron(m) for m in target_microns]
        prices = test_period[market_price_cols].copy()
        prices = prices.melt(id_vars=["date"], var_name="price_col", value_name="precio_usd_kg")
        prices["micron"] = prices["price_col"].str.extract(r"mic_(\d+)_usd").astype(int)
        prices = prices.drop(columns=["price_col"])

        scoped_signals = signals_df.copy()
        scoped_signals["date"] = pd.to_datetime(scoped_signals["date"])
        scoped_signals["micron"] = pd.to_numeric(scoped_signals["micron"], errors="coerce").astype("Int64")
        scoped_signals = scoped_signals[
            scoped_signals["date"].dt.normalize().isin(period_dates)
            & scoped_signals["micron"].isin(target_microns)
            & (scoped_signals["signal"] == "BUY")
        ][["date", "micron"]].copy()

        detail = scoped_signals.merge(prices, on=["date", "micron"], how="left")
        detail = detail.dropna(subset=["precio_usd_kg"]).copy()
        detail["strategy"] = "wooladvisor"
        detail["kilos"] = self.lot_size_kg
        detail["costo_usd"] = detail["precio_usd_kg"] * detail["kilos"]
        return detail[["date", "micron", "strategy", "precio_usd_kg", "kilos", "costo_usd"]]

    def _simulate_naive_monthly(self, test_period: pd.DataFrame, target_microns: list[int]) -> pd.DataFrame:
        period = test_period.copy().sort_values("date")
        period["year_month"] = period["date"].dt.to_period("M")
        first_week_month = period.groupby("year_month", as_index=False)["date"].min()

        rows: list[dict] = []
        for _, row in first_week_month.iterrows():
            date = row["date"]
            market_row = period.loc[period["date"] == date].iloc[0]
            for micron in target_microns:
                price_col = self._price_col_for_micron(micron)
                price = pd.to_numeric(pd.Series([market_row.get(price_col)]), errors="coerce").iloc[0]
                if pd.isna(price):
                    continue
                rows.append(
                    {
                        "date": date,
                        "micron": micron,
                        "strategy": "naive_monthly",
                        "precio_usd_kg": float(price),
                        "kilos": self.lot_size_kg,
                        "costo_usd": float(price) * self.lot_size_kg,
                    }
                )
        return pd.DataFrame(rows, columns=["date", "micron", "strategy", "precio_usd_kg", "kilos", "costo_usd"])

    def _simulate_actual_novalan(self, purchases_df: pd.DataFrame, test_period: pd.DataFrame, target_microns: list[int]) -> pd.DataFrame:
        start = test_period["date"].min()
        end = test_period["date"].max()
        scoped = purchases_df.copy()
        scoped["date"] = pd.to_datetime(scoped["date"], errors="coerce")
        scoped["micron"] = pd.to_numeric(scoped["micron_bucket"], errors="coerce").astype("Int64")
        scoped["kilos"] = pd.to_numeric(scoped["kilos_contrato"], errors="coerce")
        scoped["precio_usd_kg"] = pd.to_numeric(scoped["precio_usd_kg"], errors="coerce")
        scoped = scoped[
            scoped["date"].between(start, end)
            & scoped["micron"].isin(target_microns)
            & scoped["kilos"].notna()
            & scoped["precio_usd_kg"].notna()
        ].copy()
        scoped["strategy"] = "actual_novalan"
        scoped["costo_usd"] = scoped["kilos"] * scoped["precio_usd_kg"]
        return scoped[["date", "micron", "strategy", "precio_usd_kg", "kilos", "costo_usd"]]

    @staticmethod
    def _signal_stability(signals_df: pd.DataFrame, test_dates: pd.Series, target_microns: list[int]) -> float | None:
        scoped = signals_df.copy()
        scoped["date"] = pd.to_datetime(scoped["date"])
        scoped = scoped[scoped["date"].isin(test_dates) & scoped["micron"].isin(target_microns)].copy()
        if scoped.empty:
            return None

        changes = 0
        comparisons = 0
        for micron, block in scoped.sort_values(["micron", "date"]).groupby("micron"):
            _ = micron
            seq = block["signal"].tolist()
            if len(seq) < 2:
                continue
            comparisons += len(seq) - 1
            changes += sum(1 for i in range(1, len(seq)) if seq[i] != seq[i - 1])
        if comparisons == 0:
            return 0.0
        return float(changes / comparisons)

    @classmethod
    def _buy_precision(cls, signals_df: pd.DataFrame, test_period: pd.DataFrame, target_microns: list[int]) -> float | None:
        market = test_period[["date"] + [f"mic_{m}_usd" for m in target_microns]].copy().sort_values("date")
        market = market.set_index("date")
        scoped = signals_df.copy()
        scoped["date"] = pd.to_datetime(scoped["date"])
        scoped["micron"] = pd.to_numeric(scoped["micron"], errors="coerce").astype("Int64")
        scoped = scoped[(scoped["signal"] == "BUY") & scoped["micron"].isin(target_microns)].copy()
        scoped = scoped[scoped["date"].isin(test_period["date"])].sort_values(["micron", "date"])
        if scoped.empty:
            return None

        hits = 0
        total = 0
        for _, row in scoped.iterrows():
            date = row["date"]
            micron = int(row["micron"])
            col = f"mic_{micron}_usd"
            if date not in market.index or col not in market.columns:
                continue
            buy_price = pd.to_numeric(pd.Series([market.at[date, col]]), errors="coerce").iloc[0]
            if pd.isna(buy_price):
                continue
            # Compra buena si en las proximas 4 semanas hay precio >= al de compra.
            next_prices = market.loc[market.index > date, col].head(4)
            if len(next_prices) == 0:
                continue
            total += 1
            if pd.to_numeric(next_prices, errors="coerce").max() >= buy_price:
                hits += 1
        if total == 0:
            return None
        return float(hits / total)

    def _summarize_strategy(
        self,
        detail: pd.DataFrame,
        strategy_name: str,
        target_microns: list[int],
        baseline_naive: dict[int, float | None],
        baseline_actual: dict[int, float | None],
        wooladvisor_signals: pd.DataFrame | None = None,
        test_period: pd.DataFrame | None = None,
    ) -> dict:
        scoped = detail[detail["strategy"] == strategy_name].copy()
        by_micron: dict[str, dict] = {}

        total_kg = float(pd.to_numeric(scoped["kilos"], errors="coerce").fillna(0.0).sum())
        total_cost = float(pd.to_numeric(scoped["costo_usd"], errors="coerce").fillna(0.0).sum())
        total_avg = self._safe_weighted_avg(total_cost, total_kg)

        for micron in target_microns:
            block = scoped[scoped["micron"] == micron].copy()
            kg = float(pd.to_numeric(block["kilos"], errors="coerce").fillna(0.0).sum())
            cost = float(pd.to_numeric(block["costo_usd"], errors="coerce").fillna(0.0).sum())
            avg = self._safe_weighted_avg(cost, kg)
            by_micron[str(micron)] = {
                "avg_cost": avg,
                "kg": kg,
                "avg_cost_usd_kg": avg,
                "total_kg_purchased": kg,
                "total_cost_usd": cost,
                "n_purchases": int(len(block)),
                "cost_delta_vs_naive": self._cost_delta(avg, baseline_naive.get(micron)),
                "cost_delta_vs_actual": self._cost_delta(avg, baseline_actual.get(micron)),
            }

        signal_stability = None
        buy_precision = None
        if strategy_name == "wooladvisor" and wooladvisor_signals is not None and test_period is not None:
            signal_stability = self._signal_stability(wooladvisor_signals, test_period["date"], target_microns)
            buy_precision = self._buy_precision(wooladvisor_signals, test_period, target_microns)

        return {
            "total_avg_cost_usd_kg": total_avg,
            "total_kg": total_kg,
            "total_cost_usd": total_cost,
            "by_micron": by_micron,
            "signal_stability": signal_stability,
            "buy_precision": buy_precision,
            "cost_delta_vs_naive_pct": None if baseline_naive.get(-1) in (None, 0) or total_avg is None else (total_avg - baseline_naive[-1]) / baseline_naive[-1],
            "cost_delta_vs_actual_pct": None if baseline_actual.get(-1) in (None, 0) or total_avg is None else (total_avg - baseline_actual[-1]) / baseline_actual[-1],
            "total_savings_usd": None
            if (baseline_naive.get(-1) is None or total_avg is None)
            else float((baseline_naive[-1] - total_avg) * total_kg),
            "total_savings_vs_actual_usd": None
            if (baseline_actual.get(-1) is None or total_avg is None)
            else float((baseline_actual[-1] - total_avg) * total_kg),
            "total_savings_vs_actual": None
            if (baseline_actual.get(-1) is None or total_avg is None)
            else float((baseline_actual[-1] - total_avg) * total_kg),
        }

    def run(
        self,
        signals_df: pd.DataFrame | None = None,
        persist_outputs: bool = True,
        print_summary: bool = True,
    ) -> BacktestRunResult:
        market_df = pd.read_csv(DEFAULT_MARKET_PATH, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
        purchases_df = pd.read_csv(DEFAULT_PURCHASES_PATH, parse_dates=["date"])
        if signals_df is None:
            signals_df = pd.read_csv(DEFAULT_SIGNALS_PATH, parse_dates=["date"])
        else:
            signals_df = signals_df.copy()
            signals_df["date"] = pd.to_datetime(signals_df["date"])

        target_microns = self._target_microns(signals_df)
        test_period = self._build_test_period(market_df)

        wooladvisor = self._simulate_wooladvisor(signals_df, test_period, target_microns)
        naive = self._simulate_naive_monthly(test_period, target_microns)
        actual = self._simulate_actual_novalan(purchases_df, test_period, target_microns)

        detail = pd.concat([wooladvisor, naive, actual], ignore_index=True)
        detail = detail.sort_values(["date", "strategy", "micron"]).reset_index(drop=True)

        def micron_avg_map(strategy_name: str) -> dict[int, float | None]:
            out: dict[int, float | None] = {}
            block = detail[detail["strategy"] == strategy_name]
            for micron in target_microns:
                mic_block = block[block["micron"] == micron]
                kg = float(pd.to_numeric(mic_block["kilos"], errors="coerce").fillna(0.0).sum())
                cost = float(pd.to_numeric(mic_block["costo_usd"], errors="coerce").fillna(0.0).sum())
                out[micron] = self._safe_weighted_avg(cost, kg)
            total_kg = float(pd.to_numeric(block["kilos"], errors="coerce").fillna(0.0).sum())
            total_cost = float(pd.to_numeric(block["costo_usd"], errors="coerce").fillna(0.0).sum())
            out[-1] = self._safe_weighted_avg(total_cost, total_kg)
            return out

        naive_avg = micron_avg_map("naive_monthly")
        actual_avg = micron_avg_map("actual_novalan")

        strategies = {
            "wooladvisor": self._summarize_strategy(
                detail=detail,
                strategy_name="wooladvisor",
                target_microns=target_microns,
                baseline_naive=naive_avg,
                baseline_actual=actual_avg,
                wooladvisor_signals=signals_df,
                test_period=test_period,
            ),
            "naive_monthly": self._summarize_strategy(
                detail=detail,
                strategy_name="naive_monthly",
                target_microns=target_microns,
                baseline_naive=naive_avg,
                baseline_actual=actual_avg,
            ),
            "actual_novalan": self._summarize_strategy(
                detail=detail,
                strategy_name="actual_novalan",
                target_microns=target_microns,
                baseline_naive=naive_avg,
                baseline_actual=actual_avg,
            ),
        }

        results = {
            "test_period": {
                "start": test_period["date"].min().strftime("%Y-%m-%d"),
                "end": test_period["date"].max().strftime("%Y-%m-%d"),
                "weeks": int(test_period["date"].nunique()),
            },
            "strategies": strategies,
        }

        if persist_outputs:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            detail.to_csv(DEFAULT_DETAIL_CSV_PATH, index=False, date_format="%Y-%m-%d")
            with DEFAULT_RESULTS_JSON_PATH.open("w", encoding="utf-8") as handle:
                json.dump(results, handle, indent=2, ensure_ascii=False)

        if print_summary:
            wa = strategies["wooladvisor"]["total_avg_cost_usd_kg"]
            nv = strategies["naive_monthly"]["total_avg_cost_usd_kg"]
            ac = strategies["actual_novalan"]["total_avg_cost_usd_kg"]
            d_nv = strategies["wooladvisor"]["cost_delta_vs_naive_pct"]
            d_ac = strategies["wooladvisor"]["cost_delta_vs_actual_pct"]
            print(
                f"WoolAdvisor avg cost: ${wa:.2f}/kg | Naive: ${nv:.2f}/kg | Actual NOVALAN: ${ac:.2f}/kg"
                if None not in (wa, nv, ac)
                else "WoolAdvisor avg cost: n/a | Naive: n/a | Actual NOVALAN: n/a"
            )
            print(
                f"Savings vs naive: {(-d_nv * 100):.2f}% | vs actual: {(-d_ac * 100):.2f}%"
                if None not in (d_nv, d_ac)
                else "Savings vs naive: n/a | vs actual: n/a"
            )

        return BacktestRunResult(results=results, detail=detail)


def main() -> None:
    config = load_backtest_config()
    simulator = BacktestSimulator(config=config)
    simulator.run(persist_outputs=True, print_summary=True)


if __name__ == "__main__":
    main()
