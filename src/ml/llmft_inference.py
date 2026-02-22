"""
Adaptadores de inferencia para modelo fine-tuned (F11).
"""

from __future__ import annotations

import json
import os
import re
from typing import Any
from urllib import error, request


class LLMFTInferenceError(RuntimeError):
    """Error de inferencia remota/local para backend fine-tuned."""


def _timeout_sec() -> float:
    raw = os.getenv("WOOL_LLMFT_TIMEOUT_SEC", "8")
    try:
        value = float(raw)
    except ValueError:
        value = 8.0
    return max(1.0, min(value, 120.0))


def _provider() -> str:
    return str(os.getenv("WOOL_LLMFT_PROVIDER", "ollama")).strip().lower()


def _model_name() -> str:
    model = str(os.getenv("WOOL_LLMFT_MODEL", "")).strip()
    if not model:
        raise LLMFTInferenceError("Falta WOOL_LLMFT_MODEL para inferencia llmft.")
    return model


def _extract_json_obj(raw_text: str) -> dict[str, Any]:
    text = str(raw_text).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise LLMFTInferenceError("Respuesta LLMFT sin JSON parseable.")
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise LLMFTInferenceError(f"Respuesta LLMFT no es JSON valido: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LLMFTInferenceError("La respuesta JSON del LLMFT no es objeto.")
    return parsed


def _post_json(url: str, payload: dict[str, Any], timeout: float, headers: dict[str, str] | None = None) -> dict[str, Any]:
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = request.Request(url=url, data=encoded, headers=req_headers, method="POST")
    try:
        with request.urlopen(req, timeout=timeout) as resp:  # nosec B310 - URL controlado por variables de entorno
            body = resp.read().decode("utf-8", errors="replace")
    except error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if hasattr(exc, "read") else str(exc)
        raise LLMFTInferenceError(f"HTTP {exc.code} en proveedor LLMFT: {body[:350]}") from exc
    except error.URLError as exc:
        raise LLMFTInferenceError(f"No se pudo conectar al proveedor LLMFT: {exc}") from exc
    except TimeoutError as exc:
        raise LLMFTInferenceError(f"Timeout en proveedor LLMFT: {exc}") from exc

    try:
        parsed = json.loads(body)
    except json.JSONDecodeError as exc:
        raise LLMFTInferenceError(f"Proveedor LLMFT devolvio payload no JSON: {body[:350]}") from exc
    if not isinstance(parsed, dict):
        raise LLMFTInferenceError("Payload del proveedor LLMFT no es objeto JSON.")
    return parsed


def _prompt_messages(features_dict: dict[str, Any]) -> list[dict[str, str]]:
    prompt_features = json.dumps(features_dict, ensure_ascii=False, sort_keys=True)
    system = (
        "Eres WoolAdvisor-LLMFT. Responde SOLO con un JSON estricto con llaves: "
        "signal, confidence_pct, total_score, key_factors_json. "
        "signal debe ser BUY/HOLD/WAIT. confidence_pct entero 30-95. total_score float 0-1. "
        "key_factors_json debe ser lista JSON de textos breves."
    )
    user = f"Features de entrada:\n{prompt_features}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _predict_ollama(features_dict: dict[str, Any]) -> dict[str, Any]:
    base_url = str(os.getenv("WOOL_LLMFT_BASE_URL", "http://127.0.0.1:11434")).rstrip("/")
    model = _model_name()
    payload = {"model": model, "stream": False, "messages": _prompt_messages(features_dict), "options": {"temperature": 0}}
    response = _post_json(f"{base_url}/api/chat", payload=payload, timeout=_timeout_sec())
    message = response.get("message", {})
    content = message.get("content", "") if isinstance(message, dict) else ""
    if not content:
        raise LLMFTInferenceError("Ollama no devolvio contenido en message.content.")
    return _extract_json_obj(content)


def _predict_openai_compatible(features_dict: dict[str, Any]) -> dict[str, Any]:
    base_url = str(os.getenv("WOOL_LLMFT_BASE_URL", "")).strip().rstrip("/")
    if not base_url:
        raise LLMFTInferenceError("Falta WOOL_LLMFT_BASE_URL para openai_compatible.")
    model = _model_name()
    api_key = str(os.getenv("WOOL_LLMFT_API_KEY", "")).strip()
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    payload = {"model": model, "temperature": 0, "messages": _prompt_messages(features_dict)}
    response = _post_json(f"{base_url}/chat/completions", payload=payload, timeout=_timeout_sec(), headers=headers)
    choices = response.get("choices", [])
    if not isinstance(choices, list) or not choices:
        raise LLMFTInferenceError("openai_compatible sin choices.")
    first = choices[0] if isinstance(choices[0], dict) else {}
    message = first.get("message", {}) if isinstance(first, dict) else {}
    content = message.get("content", "") if isinstance(message, dict) else ""
    if not content:
        raise LLMFTInferenceError("openai_compatible sin message.content.")
    return _extract_json_obj(content)


def predict_signal(features_dict: dict[str, Any]) -> dict[str, Any]:
    provider = _provider()
    if provider == "ollama":
        return _predict_ollama(features_dict)
    if provider == "openai_compatible":
        return _predict_openai_compatible(features_dict)
    raise LLMFTInferenceError(f"Proveedor WOOL_LLMFT_PROVIDER no soportado: {provider}")
