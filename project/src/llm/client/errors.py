"""Errores normalizados: el resto del código nunca ve excepciones de un SDK."""

from __future__ import annotations

import importlib
import json
import math
import re


class LLMError(Exception):
    retryable = False

    def __init__(self, message: str, *, provider: str | None = None,
                 status_code: int | None = None, retry_after_s: float | None = None):
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.retry_after_s = retry_after_s

    def __str__(self) -> str:
        prefix = f"[{self.provider}] " if self.provider else ""
        code = f" (HTTP {self.status_code})" if self.status_code else ""
        return f"{prefix}{type(self).__name__}{code}: {self.args[0]}"


class ConfigError(LLMError):
    """Configuración inválida (falta precio, proveedor desconocido, etc.)."""


class AuthError(LLMError):
    """401/402/403 o API key ausente. No se reintenta: no se arregla solo."""


class BadRequestError(LLMError):
    """400/404/413/422: request inválido para ESTE proveedor (modelo, tamaño...)."""


class RefusalError(LLMError):
    """El modelo se negó a responder (stop_reason='refusal' / message.refusal)."""


class RateLimitError(LLMError):
    retryable = True


class RetryAfterTooLongError(RateLimitError):
    """Ningún proveedor está disponible y hay que esperar más que LLM_BACKOFF_MAX_S.
    `retry_after_s` indica cuántos segundos faltan para que se libere el primero."""
    retryable = False


class LLMTimeoutError(LLMError):
    retryable = True


class ProviderUnavailableError(LLMError):
    """5xx, 529 (overloaded) o fallo de red."""
    retryable = True


class InvalidJSONResponseError(LLMError):
    """complete() recibió una respuesta que no es JSON válido. `.text` tiene la respuesta."""

    def __init__(self, message: str, *, text: str = "", **kwargs):
        super().__init__(message, **kwargs)
        self.text = text


class InvalidResponseSchemaError(InvalidJSONResponseError):
    """El JSON es válido pero no cumple el `response_model` de pydantic.
    `.errors` tiene el detalle de pydantic (campo, tipo de error, mensaje)."""

    def __init__(self, message: str, *, errors: list | None = None, **kwargs):
        super().__init__(message, **kwargs)
        self.errors = errors or []


class RequestRateLimitedError(LLMError):
    """El cliente rechazó el request por su propio límite (LLM_RATE_LIMIT_*), sin llamar
    a ningún proveedor. `retry_after_s` dice en cuántos segundos hay lugar.
    No es un RateLimitError: no viene de un proveedor ni dispara fallback."""
    retryable = True


class UnsafeInputError(LLMError):
    """El texto del usuario se rechazó por seguridad, sin pasarlo al modelo de soporte.

    `source`: "blocklist" (palabra prohibida, sin llamar a ningún LLM) o "guard"
    (lo marcó el LLM evaluador). `category`: riesgo principal. `matches`: términos
    encontrados (blocklist). `scores`: puntajes por categoría (guard)."""

    def __init__(self, message: str, *, category: str, source: str,
                 matches: tuple[str, ...] = (), scores: dict[str, float] | None = None, **kwargs):
        super().__init__(message, **kwargs)
        self.category = category
        self.source = source
        self.matches = tuple(matches)
        self.scores = scores or {}


class UnsafeOutputError(LLMError):
    """La respuesta del categorizador se bloqueó por seguridad: no se debe mostrar.

    `source`: "local" (chequeo sin LLM: malas palabras, API keys, tarjetas, fragmentos
    del prompt) o "judge" (lo marcó el LLM juez). `category`: riesgo principal.
    `matches`: qué se encontró, sin mostrar el dato (p. ej. "api key"). `scores`:
    puntajes por categoría (judge)."""

    def __init__(self, message: str, *, category: str, source: str,
                 matches: tuple[str, ...] = (), scores: dict[str, float] | None = None, **kwargs):
        super().__init__(message, **kwargs)
        self.category = category
        self.source = source
        self.matches = tuple(matches)
        self.scores = scores or {}


class PromptVariablesError(LLMError):
    """Las variables de la llamada no coinciden con las del template del prompt."""


class CircuitOpenError(LLMError):
    """El circuito del proveedor está abierto por 5xx, timeouts o red: no se lo llama.
    `retry_after_s` indica cuándo se prueba de nuevo; None si se agotaron las aperturas."""


class BudgetExceededError(LLMError):
    """La llamada superaría el costo máximo por request o el presupuesto total."""


class AllProvidersFailedError(LLMError):
    def __init__(self, errors: list[LLMError]):
        detail = "; ".join(str(e) for e in errors) or "no hay proveedores"
        super().__init__(f"todos los proveedores fallaron -> {detail}")
        self.errors = errors


def map_sdk_error(sdk, exc: Exception, provider: str) -> LLMError:
    """Traduce una excepción de los SDKs `openai` o `anthropic` a LLMError.

    Ambos SDKs exponen la misma jerarquía de clases (APITimeoutError ⊂
    APIConnectionError, APIStatusError con .status_code), así que un solo
    mapper sirve para los dos.
    """
    msg = getattr(exc, "message", None) or str(exc)
    if re.fullmatch(r"Error code: \d+", msg.strip()):
        # Algunos proveedores (Gemini) mandan el error como lista y el SDK no lo lee:
        # se agrega el cuerpo para no perder el motivo ("model no longer available"...).
        body = _response_text(getattr(exc, "response", None))
        if body:
            msg = f"{msg} - {body[:400]}"
    if isinstance(exc, sdk.APITimeoutError):
        return LLMTimeoutError(msg, provider=provider)
    if isinstance(exc, sdk.APIConnectionError):
        return ProviderUnavailableError(msg, provider=provider)
    if isinstance(exc, sdk.APIStatusError):
        code = exc.status_code
        retry_after = _parse_retry_after(getattr(exc, "response", None))
        kw = dict(provider=provider, status_code=code, retry_after_s=retry_after)
        if code in (401, 402, 403):
            return AuthError(msg, **kw)
        if code == 429:
            return RateLimitError(msg, **kw)
        if code == 408:
            return LLMTimeoutError(msg, **kw)
        if code >= 500:  # incluye 529 overloaded de Anthropic
            return ProviderUnavailableError(msg, **kw)
        return BadRequestError(msg, **kw)
    return LLMError(msg, provider=provider)


def _response_text(response) -> str:
    """Mensaje del cuerpo de la respuesta de error, en una línea ("" si no hay)."""
    try:
        text = response.text
    except Exception:
        return ""
    if not isinstance(text, str):
        return ""
    try:
        data = json.loads(text)
        data = data[0] if isinstance(data, list) and data else data
        text = data.get("error", {}).get("message") or text
    except (ValueError, AttributeError):
        pass
    return " ".join(str(text).split())


def http_errors() -> tuple[tuple, tuple]:
    """Errores de red (timeouts, transporte) del cliente HTTP de los SDKs.

    Un corte a mitad de un stream llega con estos tipos, sin traducir por el SDK.
    Según la versión del SDK, el cliente HTTP es httpx2 o httpx.
    """
    timeouts, transport = [], []
    for module in ("httpx2", "httpx"):
        try:
            http = importlib.import_module(module)
        except ImportError:
            continue
        timeouts.append(http.TimeoutException)
        transport.append(http.TransportError)
    return tuple(timeouts), tuple(transport)


def _parse_retry_after(response) -> float | None:
    try:
        value = float(response.headers.get("retry-after"))
    except (AttributeError, TypeError, ValueError):
        return None
    # float() acepta "nan" e "inf", que no sirven como tiempo de espera.
    return value if math.isfinite(value) else None

