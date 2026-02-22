from __future__ import annotations

from jsonschema import validate

from src.report.narrator import NARRATOR_REPORT_SCHEMA, narrate


def _decision_json() -> dict:
    return {
        "report_date": "2026-02-13",
        "signals": [
            {
                "micron": 20,
                "signal": "BUY",
                "confidence_pct": 72,
                "key_factors": ["relative_value: barato", "inventory_urgency: alta"],
                "recommended_kg": 22000,
                "urgency": "CRITICAL",
                "estimated_cost_usd": 315040.0,
            },
            {
                "micron": 21,
                "signal": "WAIT",
                "confidence_pct": 55,
                "key_factors": ["trend: alcista", "volatility: media-alta"],
                "recommended_kg": 0,
                "urgency": "LOW",
                "estimated_cost_usd": 0.0,
            },
        ],
    }


def test_schema_validation(monkeypatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    report = narrate(_decision_json())
    validate(instance=report, schema=NARRATOR_REPORT_SCHEMA)


def test_signal_preservation(monkeypatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    decision = _decision_json()
    report = narrate(decision)
    original = {row["micron"]: row for row in decision["signals"]}
    generated = {row["micron"]: row for row in report["signals"]}
    for micron, row in original.items():
        assert generated[micron]["signal"] == row["signal"]
        assert generated[micron]["confidence_pct"] == row["confidence_pct"]
        assert generated[micron]["recommended_kg"] == row["recommended_kg"]


def test_fallback_no_api(monkeypatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    report = narrate(_decision_json())
    assert report["model_used"] == "fallback-template"
    assert isinstance(report, dict)
    assert report["signals"]


def test_reasoning_not_empty(monkeypatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    report = narrate(_decision_json())
    for signal_row in report["signals"]:
        assert len(signal_row["reasoning_es"]) > 20
