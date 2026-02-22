from __future__ import annotations

import pandas as pd
import pytest

from src.eval.backtest import (
    DEFAULT_MARKET_PATH,
    DEFAULT_PURCHASES_PATH,
    BacktestSimulator,
    load_backtest_config,
)


@pytest.fixture(scope="module")
def simulator() -> BacktestSimulator:
    return BacktestSimulator(load_backtest_config())


@pytest.fixture(scope="module")
def run_result(simulator: BacktestSimulator):
    return simulator.run(persist_outputs=False, print_summary=False)


def test_no_lookahead(simulator: BacktestSimulator, run_result) -> None:
    detail = run_result.detail
    market = pd.read_csv(DEFAULT_MARKET_PATH, parse_dates=["date"]).sort_values("date")
    test_period = simulator._build_test_period(market)

    wa = detail[detail["strategy"] == "wooladvisor"].copy()
    merged = wa.merge(
        test_period,
        on="date",
        how="left",
        suffixes=("", "_mkt"),
    )
    assert len(merged) == len(wa)

    for _, row in merged.iterrows():
        price_col = f"mic_{int(row['micron'])}_usd"
        expected = pd.to_numeric(pd.Series([row.get(price_col)]), errors="coerce").iloc[0]
        assert row["precio_usd_kg"] == pytest.approx(float(expected), rel=1e-9, abs=1e-9)


def test_naive_deterministic(simulator: BacktestSimulator) -> None:
    first = simulator.run(persist_outputs=False, print_summary=False).detail
    second = simulator.run(persist_outputs=False, print_summary=False).detail

    first_naive = first[first["strategy"] == "naive_monthly"].sort_values(["date", "micron"]).reset_index(drop=True)
    second_naive = second[second["strategy"] == "naive_monthly"].sort_values(["date", "micron"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(first_naive, second_naive)


def test_total_cost_math(run_result) -> None:
    detail = run_result.detail
    wooladvisor = detail[detail["strategy"] == "wooladvisor"]
    expected = float((wooladvisor["precio_usd_kg"] * wooladvisor["kilos"]).sum())
    observed = float(wooladvisor["costo_usd"].sum())
    assert observed == pytest.approx(expected, rel=1e-9, abs=1e-9)


def test_period_correct(simulator: BacktestSimulator, run_result) -> None:
    market = pd.read_csv(DEFAULT_MARKET_PATH, parse_dates=["date"]).sort_values("date")
    period = simulator._build_test_period(market)
    start, end = period["date"].min(), period["date"].max()

    wooladvisor = run_result.detail[run_result.detail["strategy"] == "wooladvisor"]
    assert wooladvisor["date"].between(start, end).all()


def test_actual_novalan_matches(simulator: BacktestSimulator, run_result) -> None:
    market = pd.read_csv(DEFAULT_MARKET_PATH, parse_dates=["date"]).sort_values("date")
    period = simulator._build_test_period(market)
    start, end = period["date"].min(), period["date"].max()

    target_microns = sorted(run_result.detail["micron"].dropna().astype(int).unique().tolist())
    purchases = pd.read_csv(DEFAULT_PURCHASES_PATH, parse_dates=["date"])
    expected = purchases.copy()
    expected["micron"] = pd.to_numeric(expected["micron_bucket"], errors="coerce").astype("Int64")
    expected["kilos"] = pd.to_numeric(expected["kilos_contrato"], errors="coerce")
    expected["precio_usd_kg"] = pd.to_numeric(expected["precio_usd_kg"], errors="coerce")
    expected = expected[
        expected["date"].between(start, end)
        & expected["micron"].isin(target_microns)
        & expected["kilos"].notna()
        & expected["precio_usd_kg"].notna()
    ].copy()
    expected["costo_usd"] = expected["kilos"] * expected["precio_usd_kg"]

    actual = run_result.detail[run_result.detail["strategy"] == "actual_novalan"].copy()
    assert float(actual["kilos"].sum()) == pytest.approx(float(expected["kilos"].sum()), rel=1e-9, abs=1e-9)
    assert float(actual["costo_usd"].sum()) == pytest.approx(float(expected["costo_usd"].sum()), rel=1e-9, abs=1e-9)
