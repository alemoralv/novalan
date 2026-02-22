"""
Calibracion discreta de pesos y umbrales de WoolAdvisor.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.backtest import BacktestSimulator, load_backtest_config
from src.signal.rules_engine import (
    DEFAULT_MARKET_PATH,
    DEFAULT_OPS_PATH,
    RulesEngine,
    load_rules_config,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "data" / "output"
CALIBRATION_RESULTS_PATH = OUTPUT_DIR / "calibration_results.csv"
SENSITIVITY_RESULTS_PATH = OUTPUT_DIR / "sensitivity_analysis.csv"

BUY_GRID = [0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
WAIT_GRID = [0.20, 0.25, 0.30, 0.35, 0.40]


def _normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    total = float(sum(weights.values()))
    if total <= 0:
        raise ValueError("La suma de pesos debe ser > 0.")
    return {k: float(v) / total for k, v in weights.items()}


def _build_random_weight_sample(keys: list[str], rng: np.random.Generator) -> dict[str, float]:
    sampled = rng.uniform(0.05, 0.35, size=len(keys))
    normalized = sampled / sampled.sum()
    return {k: float(v) for k, v in zip(keys, normalized, strict=False)}


def _renormalize_with_multiplier(base_weights: dict[str, float], target_key: str, multiplier: float) -> dict[str, float]:
    adjusted = dict(base_weights)
    adjusted[target_key] = adjusted[target_key] * multiplier
    return _normalize_weights(adjusted)


def _run_once(
    rules_config: dict,
    backtest: BacktestSimulator,
    run_type: str,
    metadata: dict | None = None,
) -> dict:
    metadata = metadata or {}
    engine = RulesEngine(rules_config)
    signals = engine.run_all(str(DEFAULT_MARKET_PATH), str(DEFAULT_OPS_PATH))
    bt_result = backtest.run(signals_df=signals, persist_outputs=False, print_summary=False)
    wa = bt_result.results["strategies"]["wooladvisor"]
    weights = rules_config["weights"]
    thresholds = rules_config["thresholds"]

    return {
        "run_type": run_type,
        "trend_w": float(weights["trend"]),
        "vol_w": float(weights["volatility"]),
        "rv_w": float(weights["relative_value"]),
        "qs_w": float(weights["quality_spread"]),
        "fx_w": float(weights["fx"]),
        "inv_w": float(weights["inventory_urgency"]),
        "sp_w": float(weights["supplier_premium"]),
        "buy_thresh": float(thresholds["buy_score"]),
        "wait_thresh": float(thresholds["wait_score"]),
        "avg_cost_usd_kg": wa["total_avg_cost_usd_kg"],
        "cost_delta_vs_naive": wa["cost_delta_vs_naive_pct"],
        "n_purchases": int((bt_result.detail["strategy"] == "wooladvisor").sum()),
        "signal_stability": wa["signal_stability"],
        **metadata,
    }


def run_calibration(n_samples: int = 200) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(42)
    rules_default = load_rules_config()
    backtest_config = load_backtest_config()
    backtest = BacktestSimulator(backtest_config)

    weight_keys = list(rules_default["weights"].keys())
    all_rows: list[dict] = []

    default_row = _run_once(copy.deepcopy(rules_default), backtest, run_type="default")
    all_rows.append(default_row)
    default_avg = default_row["avg_cost_usd_kg"]

    random_rows: list[dict] = []
    for idx in range(n_samples):
        cfg = copy.deepcopy(rules_default)
        cfg["weights"] = _build_random_weight_sample(weight_keys, rng)
        row = _run_once(cfg, backtest, run_type="random", metadata={"sample_idx": idx})
        random_rows.append(row)
        all_rows.append(row)

    sensitivity_rows: list[dict] = []
    for scorer in weight_keys:
        for multiplier in [0.5, 0.75, 1.0, 1.25, 1.5]:
            cfg = copy.deepcopy(rules_default)
            cfg["weights"] = _renormalize_with_multiplier(cfg["weights"], scorer, multiplier)
            row = _run_once(
                cfg,
                backtest,
                run_type="sensitivity",
                metadata={"scorer": scorer, "multiplier": multiplier},
            )
            row["cost_delta_vs_default"] = (
                None if default_avg in (None, 0) or row["avg_cost_usd_kg"] is None else (row["avg_cost_usd_kg"] - default_avg) / default_avg
            )
            sensitivity_rows.append(row)
            all_rows.append(row)

    threshold_rows: list[dict] = []
    for buy in BUY_GRID:
        for wait in WAIT_GRID:
            if buy <= wait:
                continue
            cfg = copy.deepcopy(rules_default)
            cfg["thresholds"]["buy_score"] = float(buy)
            cfg["thresholds"]["wait_score"] = float(wait)
            row = _run_once(
                cfg,
                backtest,
                run_type="threshold",
                metadata={"buy_tested": buy, "wait_tested": wait},
            )
            threshold_rows.append(row)
            all_rows.append(row)

    calibration_df = pd.DataFrame(all_rows)
    sensitivity_df = pd.DataFrame(
        [
            {
                "scorer": row["scorer"],
                "multiplier": row["multiplier"],
                "avg_cost_usd_kg": row["avg_cost_usd_kg"],
                "cost_delta_vs_default": row["cost_delta_vs_default"],
            }
            for row in sensitivity_rows
        ]
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    calibration_df.to_csv(CALIBRATION_RESULTS_PATH, index=False)
    sensitivity_df.to_csv(SENSITIVITY_RESULTS_PATH, index=False)

    eligible_random = [r for r in random_rows if r["n_purchases"] >= 10 and r["avg_cost_usd_kg"] is not None]
    top5 = sorted(eligible_random, key=lambda x: x["avg_cost_usd_kg"])[:5]

    print("Top 5 configuraciones por costo (n_purchases >= 10):")
    for i, row in enumerate(top5, start=1):
        print(
            f"{i}. avg=${row['avg_cost_usd_kg']:.4f}/kg | delta_vs_naive={row['cost_delta_vs_naive']:.2%} | "
            f"w=[{row['trend_w']:.3f},{row['vol_w']:.3f},{row['rv_w']:.3f},{row['qs_w']:.3f},{row['fx_w']:.3f},{row['inv_w']:.3f},{row['sp_w']:.3f}]"
        )

    def _max_abs_impact(series: pd.Series) -> float:
        values = pd.to_numeric(series, errors="coerce").dropna()
        if values.empty:
            return 0.0
        return float(np.abs(values).max())

    influence = sensitivity_df.groupby("scorer", as_index=False).agg(
        impact_abs_max=("cost_delta_vs_default", _max_abs_impact)
    )
    influence = influence.sort_values("impact_abs_max", ascending=False)
    print("\nScorers mas influyentes:")
    for _, row in influence.iterrows():
        print(f"- {row['scorer']}: impacto max abs {row['impact_abs_max']:.2%}")

    threshold_candidates = [r for r in threshold_rows if r["n_purchases"] >= 10 and r["avg_cost_usd_kg"] is not None]
    best_threshold = min(threshold_candidates, key=lambda x: x["avg_cost_usd_kg"]) if threshold_candidates else None
    if best_threshold:
        print(
            f"\nUmbrales optimos sugeridos: buy_score={best_threshold['buy_thresh']:.2f}, "
            f"wait_score={best_threshold['wait_thresh']:.2f}, avg=${best_threshold['avg_cost_usd_kg']:.4f}/kg"
        )

    best_overall = None
    all_eligible = [r for r in all_rows if r["n_purchases"] >= 10 and r["avg_cost_usd_kg"] is not None]
    if all_eligible:
        best_overall = min(all_eligible, key=lambda x: x["avg_cost_usd_kg"])
    if best_overall:
        print("\nRecomendacion para rules.yaml:")
        print(
            "Actualizar pesos a "
            f"trend={best_overall['trend_w']:.3f}, vol={best_overall['vol_w']:.3f}, rv={best_overall['rv_w']:.3f}, "
            f"qs={best_overall['qs_w']:.3f}, fx={best_overall['fx_w']:.3f}, inv={best_overall['inv_w']:.3f}, sp={best_overall['sp_w']:.3f}"
        )
        print(
            f"y umbrales buy_score={best_overall['buy_thresh']:.2f}, wait_score={best_overall['wait_thresh']:.2f} "
            f"(avg_cost=${best_overall['avg_cost_usd_kg']:.4f}/kg)."
        )

    return calibration_df, sensitivity_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibracion de reglas WoolAdvisor")
    parser.add_argument("--n-samples", type=int, default=200, help="Cantidad de muestras aleatorias para pesos.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_calibration(n_samples=args.n_samples)


if __name__ == "__main__":
    main()
