"""
Genera un reporte narrativo en espanol a partir del decision JSON.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jsonschema import validate


DEBUG_LOG_PATH = Path(__file__).resolve().parents[2] / ".cursor" / "debug.log"


def _debug_log(run_id: str, hypothesis_id: str, location: str, message: str, data: dict[str, Any]) -> None:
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


def _load_env_file(env_path: Path | None = None) -> None:
    path = env_path or (Path(__file__).resolve().parents[2] / ".env")
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and ((value[0] == '"' and value[-1] == '"') or (value[0] == "'" and value[-1] == "'")):
            value = value[1:-1]
        os.environ.setdefault(key, value)


NARRATOR_REPORT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "report_date",
        "generated_at",
        "model_used",
        "executive_summary_es",
        "market_context_es",
        "data_coverage_es",
        "signal_diagnostics_es",
        "risk_watchouts_es",
        "recommended_actions_es",
        "analysis_context",
        "signals",
        "total_recommended_kg",
        "total_estimated_cost_usd",
    ],
    "properties": {
        "report_date": {"type": "string"},
        "generated_at": {"type": "string"},
        "model_used": {"type": "string"},
        "executive_summary_es": {"type": "string", "minLength": 1},
        "market_context_es": {"type": "string", "minLength": 1},
        "data_coverage_es": {"type": "string", "minLength": 1},
        "signal_diagnostics_es": {"type": "string", "minLength": 1},
        "risk_watchouts_es": {"type": "string", "minLength": 1},
        "recommended_actions_es": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "analysis_context": {"type": "object"},
        "signals": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "micron",
                    "signal",
                    "confidence_pct",
                    "reasoning_es",
                    "key_factors",
                    "recommended_kg",
                    "urgency",
                    "estimated_cost_usd",
                ],
                "properties": {
                    "micron": {"type": "integer"},
                    "signal": {"type": "string"},
                    "confidence_pct": {"type": "number"},
                    "reasoning_es": {"type": "string", "minLength": 1},
                    "key_factors": {"type": "array", "items": {"type": "string"}},
                    "recommended_kg": {"type": "number"},
                    "urgency": {"type": "string"},
                    "estimated_cost_usd": {"type": "number"},
                },
                "additionalProperties": True,
            },
        },
        "total_recommended_kg": {"type": "number"},
        "total_estimated_cost_usd": {"type": "number"},
    },
    "additionalProperties": True,
}

SYSTEM_PROMPT = """Eres un analista senior de commodities especializado en lana merina australiana.
Tu audiencia es el director de compras de una empresa textil mexicana.
Redacta en espanol profesional pero accesible, sin jerga financiera innecesaria.

REGLAS ESTRICTAS:
- NO cambies ningun numero, senal, o recomendacion del JSON.
- NO inventes datos que no esten en el JSON.
- Usa TODO el contenido de analysis_context para sustentar el analisis.
- Genera:
  - executive_summary_es (4-6 oraciones),
  - market_context_es (3-4 oraciones),
  - data_coverage_es (2-4 oraciones sobre alcance temporal y volumen de datos),
  - signal_diagnostics_es (3-5 oraciones sobre distribuciones, confianza y scoring),
  - risk_watchouts_es (3-5 oraciones con alertas operativas y de mercado),
  - recommended_actions_es (3-5 bullets breves como lista JSON de strings),
  - reasoning_es para cada micronaje (2-4 oraciones).
- Responde SOLO con un JSON valido, sin markdown ni texto adicional."""


def _resolve_model(model: str | None) -> str:
    if model and str(model).strip():
        return str(model).strip()
    env_model = str(os.getenv("NARRATOR_MODEL", "")).strip()
    if env_model:
        return env_model
    return "claude-sonnet-4-20250514"


def _openai_reasoning() -> dict[str, str] | None:
    raw = str(os.getenv("OPENAI_REASONING_EFFORT", "")).strip().lower()
    if raw in {"low", "medium", "high"}:
        return {"effort": raw}
    return None


def _extract_json_object(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    if not raw:
        raise ValueError("Respuesta LLM vacia.")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start >= 0 and end > start:
            return json.loads(raw[start : end + 1])
        raise


def _coerce_key_factors(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        try:
            loaded = json.loads(stripped)
            if isinstance(loaded, list):
                return [str(item) for item in loaded]
        except json.JSONDecodeError:
            pass
        return [stripped]
    return []


def _normalize_input_signals(decision_json: dict) -> list[dict[str, Any]]:
    raw_signals = decision_json.get("signals")
    if isinstance(raw_signals, list) and raw_signals:
        return [dict(item) for item in raw_signals if isinstance(item, dict)]

    raw_allocations = decision_json.get("allocations")
    if isinstance(raw_allocations, list):
        normalized = []
        for item in raw_allocations:
            if not isinstance(item, dict):
                continue
            normalized.append(
                {
                    "micron": int(item.get("micron")),
                    "signal": str(item.get("signal", "WAIT")),
                    "confidence_pct": float(item.get("confidence_pct", 50)),
                    "key_factors": _coerce_key_factors(item.get("key_factors")),
                    "recommended_kg": int(item.get("recommended_kg", 0)),
                    "urgency": str(item.get("urgency", item.get("urgency_label", "MODERATE"))),
                    "estimated_cost_usd": float(item.get("estimated_cost_usd", 0.0)),
                }
            )
        return normalized

    raise ValueError("decision_json no contiene 'signals' ni 'allocations' validos.")


def _base_report_from_input(decision_json: dict) -> dict[str, Any]:
    input_signals = _normalize_input_signals(decision_json)
    report_date = str(
        decision_json.get("report_date")
        or decision_json.get("date")
        or datetime.now(UTC).strftime("%Y-%m-%d")
    )
    generated_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    analysis_context = decision_json.get("analysis_context")
    if not isinstance(analysis_context, dict):
        analysis_context = {}

    normalized = []
    for row in input_signals:
        normalized.append(
            {
                "micron": int(row.get("micron")),
                "signal": str(row.get("signal", "WAIT")),
                "confidence_pct": float(row.get("confidence_pct", 50)),
                "reasoning_es": str(row.get("reasoning_es", "")).strip(),
                "key_factors": _coerce_key_factors(row.get("key_factors")),
                "recommended_kg": int(row.get("recommended_kg", 0)),
                "urgency": str(row.get("urgency", row.get("urgency_label", "MODERATE"))),
                "estimated_cost_usd": float(row.get("estimated_cost_usd", 0.0)),
            }
        )

    total_kg = int(sum(int(item["recommended_kg"]) for item in normalized))
    total_cost = float(sum(float(item["estimated_cost_usd"]) for item in normalized))

    return {
        "report_date": report_date,
        "generated_at": generated_at,
        "model_used": "fallback-template",
        "executive_summary_es": "",
        "market_context_es": "",
        "data_coverage_es": "",
        "signal_diagnostics_es": "",
        "risk_watchouts_es": "",
        "recommended_actions_es": [],
        "analysis_context": analysis_context,
        "signals": normalized,
        "total_recommended_kg": total_kg,
        "total_estimated_cost_usd": round(total_cost, 2),
    }


def _validate_preservation(candidate: dict[str, Any], original: dict[str, Any]) -> bool:
    original_map = {int(row["micron"]): row for row in original["signals"]}
    candidate_map = {}
    for row in candidate.get("signals", []):
        micron = int(row.get("micron"))
        candidate_map[micron] = row

    if set(original_map.keys()) != set(candidate_map.keys()):
        return False

    for micron, src in original_map.items():
        out = candidate_map[micron]
        if str(out.get("signal")) != str(src.get("signal")):
            return False
        if float(out.get("confidence_pct")) != float(src.get("confidence_pct")):
            return False
        if int(out.get("recommended_kg")) != int(src.get("recommended_kg")):
            return False
    return True


def _fill_invariant_fields(candidate: dict[str, Any], base: dict[str, Any], model_used: str) -> dict[str, Any]:
    merged = dict(base)
    merged.update(candidate)
    merged["model_used"] = model_used

    base_by_micron = {int(row["micron"]): row for row in base["signals"]}
    out_signals = []
    for out in merged.get("signals", []):
        micron = int(out.get("micron"))
        src = base_by_micron[micron]
        reasoning = str(out.get("reasoning_es", src.get("reasoning_es", ""))).strip()
        if not reasoning:
            factors = ", ".join(_coerce_key_factors(src.get("key_factors", []))) or "sin factores adicionales"
            reasoning = (
                f"Micronaje {micron} con señal {src.get('signal')} y confianza {int(round(float(src.get('confidence_pct', 0))))}%. "
                f"Factores observados: {factors}. "
                f"Recomendación cuantitativa: {int(src.get('recommended_kg', 0)):,} kg."
            )
        out_signals.append(
            {
                "micron": micron,
                "signal": src["signal"],
                "confidence_pct": src["confidence_pct"],
                "reasoning_es": reasoning,
                "key_factors": _coerce_key_factors(src.get("key_factors", [])),
                "recommended_kg": src["recommended_kg"],
                "urgency": str(src.get("urgency", "MODERATE")),
                "estimated_cost_usd": float(src.get("estimated_cost_usd", 0.0)),
            }
        )

    merged["signals"] = out_signals
    merged["report_date"] = str(base["report_date"])
    merged["generated_at"] = datetime.now(UTC).replace(microsecond=0).isoformat()
    merged["analysis_context"] = base.get("analysis_context", {})
    merged["total_recommended_kg"] = int(sum(int(row["recommended_kg"]) for row in out_signals))
    merged["total_estimated_cost_usd"] = round(float(sum(float(row["estimated_cost_usd"]) for row in out_signals)), 2)
    merged["recommended_actions_es"] = [
        str(item).strip()
        for item in (merged.get("recommended_actions_es") if isinstance(merged.get("recommended_actions_es"), list) else [])
        if str(item).strip()
    ]
    if not str(merged.get("executive_summary_es", "")).strip():
        merged["executive_summary_es"] = (
            f"Reporte generado para {merged['report_date']} con "
            f"{len(out_signals)} micronajes y recomendación total de {merged['total_recommended_kg']:,} kg."
        )
    if not str(merged.get("market_context_es", "")).strip():
        merged["market_context_es"] = "Contexto de mercado generado a partir de señales, mercado y operación disponibles."
    if not str(merged.get("data_coverage_es", "")).strip():
        merged["data_coverage_es"] = "Cobertura calculada con datos observados hasta la fecha objetivo, sin extrapolación."
    if not str(merged.get("signal_diagnostics_es", "")).strip():
        merged["signal_diagnostics_es"] = "Diagnóstico construido con distribución de señales, confianza y score observados."
    if not str(merged.get("risk_watchouts_es", "")).strip():
        merged["risk_watchouts_es"] = "Monitorear semanalmente cobertura, FX y diferenciales por micronaje."
    if not merged["recommended_actions_es"]:
        merged["recommended_actions_es"] = [
            "Verificar cobertura por micronaje antes de cerrar compras.",
            "Priorizar ejecución en señales BUY con mayor urgencia.",
            "Revisar variaciones de mercado y recalibrar la siguiente semana.",
        ]
    return merged


def _build_fallback_report(base: dict[str, Any]) -> dict[str, Any]:
    report = dict(base)
    n = len(report["signals"])
    n_buy = sum(1 for row in report["signals"] if str(row["signal"]).upper() == "BUY")
    total_kg = int(report["total_recommended_kg"])
    total_cost = float(report["total_estimated_cost_usd"])
    ctx = report.get("analysis_context", {}) if isinstance(report.get("analysis_context"), dict) else {}
    coverage = ctx.get("coverage", {}) if isinstance(ctx.get("coverage"), dict) else {}
    weekly_dist = ctx.get("weekly_signal_distribution", {}) if isinstance(ctx.get("weekly_signal_distribution"), dict) else {}
    trailing_dist = (
        ctx.get("trailing_12w_signal_distribution", {})
        if isinstance(ctx.get("trailing_12w_signal_distribution"), dict)
        else {}
    )
    conf = ctx.get("confidence_stats", {}) if isinstance(ctx.get("confidence_stats"), dict) else {}
    alloc = ctx.get("allocation_summary", {}) if isinstance(ctx.get("allocation_summary"), dict) else {}
    market_ctx = ctx.get("market_context_snapshot", {}) if isinstance(ctx.get("market_context_snapshot"), dict) else {}
    backtest_ctx = ctx.get("backtest_context", {}) if isinstance(ctx.get("backtest_context"), dict) else {}

    report["executive_summary_es"] = (
        f"Reporte semanal WoolAdvisor ({report['report_date']}) con {n} micronajes evaluados y {n_buy} senales BUY. "
        f"La recomendacion consolidada es {alloc.get('global_signal', 'WAIT')} con {total_kg:,} kg sugeridos "
        f"y costo estimado de USD ${total_cost:,.2f}. "
        f"La confianza semanal promedio es {conf.get('mean', 'n/d')} (min {conf.get('min', 'n/d')}, max {conf.get('max', 'n/d')}). "
        f"La distribucion semanal de senales es {weekly_dist} y la ventana de 12 semanas muestra {trailing_dist}."
    )
    report["market_context_es"] = (
        f"El entorno de mercado integra AUD/USD momentum {market_ctx.get('audusd_momentum', 'n/d')}, "
        f"spread fino/grueso {market_ctx.get('spread_fine_coarse', 'n/d')} y pendiente a 8 semanas "
        f"{market_ctx.get('spread_slope_8w', 'n/d')}. "
        f"En operacion se observa lead time promedio {market_ctx.get('avg_lead_time_days', 'n/d')} dias, "
        f"tendencia de lead time {market_ctx.get('lead_time_trend', 'n/d')} y concentracion de proveedores "
        f"(HHI) {market_ctx.get('herfindahl_supplier', 'n/d')}."
    )
    report["data_coverage_es"] = (
        f"El analisis usa cobertura de senales {coverage.get('signals')}, mercado {coverage.get('market_features')} "
        f"y operacion {coverage.get('ops_features')}. "
        f"Se incorporan {coverage.get('pending_contracts_rows', 0)} filas de contratos pendientes para ajuste de cobertura. "
        f"Se evita extrapolacion fuera de la fecha objetivo y solo se usan observaciones disponibles hasta el corte."
    )
    report["signal_diagnostics_es"] = (
        f"La distribucion semanal fue {weekly_dist}, frente al contexto de 12 semanas {trailing_dist}. "
        f"El promedio de confianza fue {conf.get('mean', 'n/d')} y el rango observado fue "
        f"{conf.get('min', 'n/d')} a {conf.get('max', 'n/d')}. "
        f"El resumen de asignacion indica {alloc.get('buy_rows', 0)} filas BUY y "
        f"{alloc.get('total_recommended_kg', 0):,} kg sugeridos."
    )
    report["risk_watchouts_es"] = (
        "Riesgos clave: (1) micronajes con urgencia alta sin gatillo BUY pueden mantener tension de abastecimiento, "
        "(2) un AUD fortaleciendose puede elevar costo efectivo en USD, "
        "(3) variaciones de spread fino/grueso pueden cambiar atractivo relativo entre buckets. "
        "Se recomienda monitoreo semanal de cobertura y de dispersion de confianza para detectar cambios de regimen."
    )
    report["recommended_actions_es"] = [
        "Validar semanalmente coberturas por micronaje contra consumo mensual estimado y pendientes en transito.",
        "Priorizar ejecucion en micronajes con señal BUY y brecha de cobertura positiva.",
        "Revisar sensibilidad a AUD/USD y spread fino/grueso antes de confirmar volumen final.",
        "Comparar costos efectivos contra baseline naive y compras reales para ajustar umbrales de decision.",
    ]

    backtest_wa = backtest_ctx.get("wooladvisor", {}) if isinstance(backtest_ctx.get("wooladvisor"), dict) else {}
    if backtest_wa:
        report["signal_diagnostics_es"] += (
            f" Contexto historico holdout: delta vs naive {backtest_wa.get('cost_delta_vs_naive_pct')}, "
            f"delta vs actual {backtest_wa.get('cost_delta_vs_actual_pct')}, estabilidad "
            f"{backtest_wa.get('signal_stability')} y precision BUY {backtest_wa.get('buy_precision')}."
        )

    micron_ctx = {}
    if isinstance(ctx.get("by_micron"), list):
        micron_ctx = {int(row.get("micron")): row for row in ctx["by_micron"] if isinstance(row, dict) and row.get("micron") is not None}
    for item in report["signals"]:
        mic_ctx = micron_ctx.get(int(item["micron"]), {})
        key_factors = ", ".join(item.get("key_factors", [])) or "sin factores adicionales"
        item["reasoning_es"] = (
            f"El micronaje {item['micron']} muestra senal {item['signal']} con confianza del "
            f"{int(round(float(item['confidence_pct'])))}% y score {mic_ctx.get('total_score', 'n/d')}. "
            f"Precio actual USD/kg {mic_ctx.get('market_price_usd_kg', 'n/d')}, percentil 156w "
            f"{mic_ctx.get('relative_percentile_156w', 'n/d')} y z-score 52w {mic_ctx.get('zscore_52w', 'n/d')}. "
            f"Consumo mensual estimado {mic_ctx.get('rolling_monthly_consumption_kg', 'n/d')} kg, "
            f"meses desde ultima compra {mic_ctx.get('months_since_last_purchase', 'n/d')}, "
            f"pendiente {mic_ctx.get('pending_contracts_kg', 'n/d')} kg. "
            f"Factores clave: {key_factors}. Recomendacion: {int(item['recommended_kg']):,} kg."
        )

    validate(instance=report, schema=NARRATOR_REPORT_SCHEMA)
    return report


def _call_anthropic(model: str, key: str, decision_json: dict) -> dict[str, Any]:
    from anthropic import Anthropic

    client = Anthropic(api_key=key)
    message = client.messages.create(
        model=model,
        max_tokens=1200,
        temperature=0,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": json.dumps(decision_json, ensure_ascii=False)}],
    )
    text = "".join(block.text for block in message.content if hasattr(block, "text"))
    return _extract_json_object(text)


def _call_openai(model: str, key: str, decision_json: dict) -> dict[str, Any]:
    from openai import OpenAI

    client = OpenAI(api_key=key)
    reasoning = _openai_reasoning()
    if model.startswith("gpt-5"):
        payload: dict[str, Any] = {
            "model": model,
            "input": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(decision_json, ensure_ascii=False)},
            ],
        }
        if reasoning:
            payload["reasoning"] = reasoning
        try:
            response = client.responses.create(**payload)
        except Exception:
            # Retry once without reasoning in case the server rejects it.
            if "reasoning" not in payload:
                raise
            payload.pop("reasoning", None)
            response = client.responses.create(**payload)

        text = str(getattr(response, "output_text", "") or "").strip()
        if text:
            return _extract_json_object(text)

        output = getattr(response, "output", []) or []
        chunks: list[str] = []
        for item in output:
            if getattr(item, "type", None) != "message":
                continue
            for part in getattr(item, "content", []) or []:
                if getattr(part, "type", None) in {"output_text", "text"}:
                    chunk = str(getattr(part, "text", "")).strip()
                    if chunk:
                        chunks.append(chunk)
        return _extract_json_object("".join(chunks))

    payload = {
        "model": model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(decision_json, ensure_ascii=False)},
        ],
    }
    response = client.chat.completions.create(**payload)
    content = response.choices[0].message.content or ""
    return _extract_json_object(content)


def _call_ollama(model: str, decision_json: dict) -> dict[str, Any]:
    import requests

    payload = {
        "model": model,
        "system": SYSTEM_PROMPT,
        "prompt": json.dumps(decision_json, ensure_ascii=False),
        "stream": False,
        "format": "json",
    }
    response = requests.post("http://localhost:11434/api/generate", json=payload, timeout=20)
    response.raise_for_status()
    body = response.json()
    return _extract_json_object(str(body.get("response", "")))


def narrate(
    decision_json: dict,
    model: str | None = None,
    api_key: str | None = None,
) -> dict:
    _load_env_file()
    base_report = _base_report_from_input(decision_json)
    resolved_model = _resolve_model(model)
    run_id = f"narrate-{int(datetime.now(UTC).timestamp() * 1000)}"
    reasoning = _openai_reasoning()

    # region agent log
    _debug_log(
        run_id=run_id,
        hypothesis_id="H1",
        location="src/report/narrator.py:narrate",
        message="Narrate entry configuration snapshot",
        data={
            "resolved_model": resolved_model,
            "has_anthropic_key": bool(api_key or os.getenv("ANTHROPIC_API_KEY")),
            "has_openai_key": bool(api_key or os.getenv("OPENAI_API_KEY")),
            "reasoning_effort": None if reasoning is None else reasoning.get("effort"),
        },
    )
    # endregion

    anthropic_key = api_key or os.getenv("ANTHROPIC_API_KEY")
    if anthropic_key:
        # region agent log
        _debug_log(
            run_id=run_id,
            hypothesis_id="H2",
            location="src/report/narrator.py:narrate",
            message="Attempting Anthropic provider first",
            data={"provider": "anthropic", "model": resolved_model},
        )
        # endregion
        try:
            candidate = _call_anthropic(model=resolved_model, key=anthropic_key, decision_json=decision_json)
            candidate = _fill_invariant_fields(candidate, base_report, resolved_model)
            if _validate_preservation(candidate, base_report):
                # region agent log
                _debug_log(
                    run_id=run_id,
                    hypothesis_id="H2",
                    location="src/report/narrator.py:narrate",
                    message="Anthropic provider succeeded",
                    data={"provider": "anthropic", "model_used": resolved_model},
                )
                # endregion
                validate(instance=candidate, schema=NARRATOR_REPORT_SCHEMA)
                return candidate
        except Exception as exc:
            # region agent log
            _debug_log(
                run_id=run_id,
                hypothesis_id="H2",
                location="src/report/narrator.py:narrate",
                message="Anthropic provider failed",
                data={"provider": "anthropic", "error_type": type(exc).__name__},
            )
            # endregion

    openai_key = api_key or os.getenv("OPENAI_API_KEY")
    if openai_key:
        # region agent log
        _debug_log(
            run_id=run_id,
            hypothesis_id="H3",
            location="src/report/narrator.py:narrate",
            message="Attempting OpenAI provider",
            data={
                "provider": "openai",
                "model": resolved_model,
                "reasoning_effort": None if reasoning is None else reasoning.get("effort"),
            },
        )
        # endregion
        try:
            candidate = _call_openai(model=resolved_model, key=openai_key, decision_json=decision_json)
            candidate = _fill_invariant_fields(candidate, base_report, resolved_model)
            if _validate_preservation(candidate, base_report):
                # region agent log
                _debug_log(
                    run_id=run_id,
                    hypothesis_id="H3",
                    location="src/report/narrator.py:narrate",
                    message="OpenAI provider succeeded",
                    data={"provider": "openai", "model_used": resolved_model},
                )
                # endregion
                validate(instance=candidate, schema=NARRATOR_REPORT_SCHEMA)
                return candidate
        except Exception as exc:
            # region agent log
            _debug_log(
                run_id=run_id,
                hypothesis_id="H3",
                location="src/report/narrator.py:narrate",
                message="OpenAI provider failed",
                data={
                    "provider": "openai",
                    "error_type": type(exc).__name__,
                    "error_text_preview": str(exc)[:180],
                },
            )
            # endregion

    try:
        # region agent log
        _debug_log(
            run_id=run_id,
            hypothesis_id="H4",
            location="src/report/narrator.py:narrate",
            message="Attempting Ollama fallback",
            data={"provider": "ollama", "model": resolved_model},
        )
        # endregion
        candidate = _call_ollama(model=resolved_model, decision_json=decision_json)
        candidate = _fill_invariant_fields(candidate, base_report, f"ollama:{resolved_model}")
        if _validate_preservation(candidate, base_report):
            # region agent log
            _debug_log(
                run_id=run_id,
                hypothesis_id="H4",
                location="src/report/narrator.py:narrate",
                message="Ollama fallback succeeded",
                data={"provider": "ollama", "model_used": resolved_model},
            )
            # endregion
            validate(instance=candidate, schema=NARRATOR_REPORT_SCHEMA)
            return candidate
    except Exception as exc:
        # region agent log
        _debug_log(
            run_id=run_id,
            hypothesis_id="H4",
            location="src/report/narrator.py:narrate",
            message="Ollama fallback failed",
            data={"provider": "ollama", "error_type": type(exc).__name__},
        )
        # endregion

    # region agent log
    _debug_log(
        run_id=run_id,
        hypothesis_id="H4",
        location="src/report/narrator.py:narrate",
        message="Using template fallback report",
        data={"provider": "fallback-template"},
    )
    # endregion
    return _build_fallback_report(base_report)


def main() -> None:
    print("narrator listo. Usar narrate(decision_json) para generar reportes.")


if __name__ == "__main__":
    main()
