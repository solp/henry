"""Conector multi-proveedor para LLMs (OpenAI, Anthropic, ...).

Capas:
    LLMProvider  -> interfaz común. Cada proveedor traduce SU SDK a un formato
                    neutro (RawCompletion) y SUS errores a la jerarquía LLMError.
    LLMClient    -> lógica transversal, independiente del proveedor:
                    reintentos con backoff, fallback entre proveedores,
                    control de costo (por request y presupuesto total),
                    medición de latencia y registro de métricas.

Distribución del paquete `llm`:
    errors.py              -> jerarquía LLMError + map_sdk_error
    provider.py            -> LLMProvider, RawCompletion, Usage, Price, registro y precios por defecto
    client.py              -> LLMResponse, CallRecord y LLMClient
    openai_provider.py     -> OpenAIProvider
    anthropic_provider.py  -> AnthropicProvider
El paquete no lee variables de entorno: recibe la configuración como un dict. De
dónde sale (un .env, os.environ, un test) lo decide quien lo usa (ver ../main.py).
`from_settings` carga el template de sistema versionado de llm/prompts/ y, en cada
llamada, arma el system final con las `variables` recibidas. No se puede pasar otro.

Uso rápido (con src/ en el path):
    from llm.client.client import LLMClient
    client = LLMClient.from_settings({
        "LLM_PRIMARY_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "...",
        "LLM_SECONDARY_PROVIDER": "openai", "GROQ_API_KEY": "...",
    })
    resp = client.complete("¿Qué es un embedding?", max_tokens=300)
    print(resp.text, resp.provider, resp.cost_usd, resp.latency_ms)

    stream = client.stream("¿Qué es un embedding?", max_tokens=300)
    for texto in stream:
        print(texto, end="", flush=True)
    print(stream.response.cost_usd)
    print(client.summary())
"""

from __future__ import annotations

import html
import json
import logging
import random
import re
import secrets
import statistics
import time
import uuid
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import Any, Callable, Generator, Iterator, Mapping

from pydantic import BaseModel, ValidationError

from config.config import BOUNDARY_VARIABLE, TICKET_VARIABLE, load_prompt

from .circuit_breaker import (  # noqa: F401  (re-exportados)
    CIRCUIT_CLOSED,
    CIRCUIT_HALF_OPEN,
    CIRCUIT_OPEN,
    CircuitBreaker,
)
from .errors import (  # noqa: F401  (re-exportados para quien importe este módulo)
    AllProvidersFailedError,
    AuthError,
    BadRequestError,
    BudgetExceededError,
    CircuitOpenError,
    ConfigError,
    InvalidJSONResponseError,
    InvalidResponseSchemaError,
    LLMError,
    LLMTimeoutError,
    PromptVariablesError,
    RequestRateLimitedError,
    ProviderUnavailableError,
    RateLimitError,
    RefusalError,
    RetryAfterTooLongError,
    http_errors,
    map_sdk_error,
)
from ..metrics import METRICS_FILE_KEY, MetricsSink, metrics_from_settings
from .prompt_template import PromptTemplate
from .rate_limiter import RequestRateLimiter
from .provider import (  # noqa: F401  (re-exportados)
    DEFAULT_MODELS,
    DEFAULT_PRICING,
    GROQ_BASE_URL,
    PROVIDER_ANTHROPIC,
    PROVIDER_OPENAI,
    LLMProvider,
    Price,
    RawCompletion,
    StreamChunk,
    Usage,
    provider_types,
)

log = logging.getLogger("llm")

RATE_LIMIT_KEY = "LLM_RATE_LIMIT_RPM"
DEFAULT_RATE_LIMIT_RPM = 60.0
DEFAULT_RATE_LIMIT_BURST = 10


def rate_limit_from_settings(value: str) -> float | None:
    """Requests por minuto. Vacío: el valor por defecto. "off" lo desactiva (no recomendado)."""
    value = value.split("#")[0].strip().lower()
    if not value:
        return DEFAULT_RATE_LIMIT_RPM
    if value == "off":
        log.warning("%s=off: the client does not rate-limit requests", RATE_LIMIT_KEY)
        return None
    try:
        rpm = float(value)
    except ValueError:
        raise ConfigError(f"valor inválido para {RATE_LIMIT_KEY}={value!r}") from None
    if not rpm > 0:
        raise ConfigError(f"{RATE_LIMIT_KEY} tiene que ser mayor a 0 (o \"off\")")
    return rpm

DEFAULT_MAX_TOKENS=1024

# ---------------------------------------------------------------------------
# Tipos de datos
# ---------------------------------------------------------------------------
@dataclass
class LLMResponse:
    """Respuesta final del cliente: lo que devolvió el proveedor + lo que midió el cliente."""
    text: str
    provider: str             # nombre del proveedor que respondió (tras fallback)
    model: str                # modelo que respondió
    usage: Usage              # tokens: input, output, caché, razonamiento, total
    cost_usd: float
    latency_ms: float
    attempts: int             # intentos en ese proveedor (1 = sin reintentos)
    stop_reason: str | None = None
    id: str | None = None     # id de la respuesta en el proveedor
    data: Any = None          # complete(): el JSON de `text` ya parseado (o la instancia del
                              # response_model); stream(): None
    raw: Any = field(default=None, repr=False, compare=False)  # respuesta original del SDK
    fallback_reason: str | None = None  # si respondió otro modelo del mismo proveedor, por qué

    def to_dict(self) -> dict:
        """Todo menos `raw`, listo para loguear o serializar a JSON."""
        data = self.data.model_dump() if isinstance(self.data, BaseModel) else self.data
        return {"text": self.text, "data": data, "provider": self.provider, "model": self.model,
                "usage": self.usage.to_dict(), "cost_usd": self.cost_usd,
                "latency_ms": round(self.latency_ms, 1), "attempts": self.attempts,
                "stop_reason": self.stop_reason, "id": self.id}


_JSON_FENCE = re.compile(r"\s*```(?:json)?\s*(.*?)\s*```\s*", re.DOTALL)


def parse_json_response(text: str, provider: str | None = None) -> Any:
    """json.loads de la respuesta. Acepta el JSON envuelto en un bloque ```json ... ```,
    que algunos modelos agregan aunque se les pida solo JSON."""
    try:
        return json.loads(text)
    except ValueError:
        pass
    fenced = _JSON_FENCE.fullmatch(text or "")
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except ValueError:
            pass
    raise InvalidJSONResponseError("la respuesta no es un JSON válido", provider=provider, text=text)


def validate_response(data: Any, model: type[BaseModel], text: str = "",
                      provider: str | None = None) -> BaseModel:
    """Valida el JSON ya parseado contra el modelo pydantic."""
    try:
        return model.model_validate(data)
    except ValidationError as e:
        detail = "; ".join(f"{'.'.join(map(str, err['loc'])) or '(raíz)'}: {err['msg']}"
                           for err in e.errors())
        raise InvalidResponseSchemaError(
            f"la respuesta no cumple el formato {model.__name__}: {detail}",
            provider=provider, text=text, errors=e.errors(include_url=False)) from None


@dataclass
class CallRecord:
    provider: str
    model: str
    ok: bool
    latency_ms: float
    attempt: int
    usage: Usage = field(default_factory=Usage)
    cost_usd: float = 0.0
    error: str | None = None
    ts: float = field(default_factory=time.time)
    error_type: str | None = None     # clase del error (RateLimitError, LLMTimeoutError...)
    status_code: int | None = None    # HTTP, si el error lo trae
    decision: str | None = None       # qué hizo el cliente después: "retry" o "next_provider"

    def to_metrics(self) -> dict:
        return {"provider": self.provider, "model": self.model, "attempt": self.attempt,
                "ok": self.ok, "error_type": self.error_type, "status_code": self.status_code,
                "error": self.error, "decision": self.decision,
                "latency_s": round(self.latency_ms / 1000, 3), "tokens": _tokens(self.usage),
                "cost_usd": round(self.cost_usd, 8)}


def _tokens(u: Usage) -> dict:
    """prompt incluye los tokens de caché; completion incluye los de razonamiento."""
    prompt = u.input_tokens + u.cache_read_tokens + u.cache_write_tokens
    return {"prompt": prompt, "completion": u.output_tokens, "total": prompt + u.output_tokens}


class _RequestErrors(list):
    """Errores de un request (para el error final) y proveedores salteados sin hacer
    un intento HTTP (circuito abierto, en espera por 429, presupuesto)."""

    def __init__(self):
        super().__init__()
        self.skipped: list[dict] = []

    def skip(self, provider: str, reason: str, e: LLMError) -> None:
        self.append(e)
        self.skipped.append({"provider": provider, "reason": reason, "error_type": type(e).__name__,
                             "error": str(e)})


def _skip(errors: list, provider: str, reason: str, e: LLMError) -> None:
    if isinstance(errors, _RequestErrors):
        errors.skip(provider, reason, e)
    else:
        errors.append(e)


@dataclass
class _Trace:
    """Estado del cliente al empezar un request, para armar su registro de métricas."""
    kind: str
    started: datetime
    t0: float
    first_record: int
    slept_s: float
    waits: int
    circuits: dict
    errors: _RequestErrors = field(default_factory=_RequestErrors)
    candidates: list = field(default_factory=list)   # proveedores del request, en orden


def _label(provider: str | None, model: str | None) -> str | None:
    return f"{provider}:{model}" if provider and model else None


def fallback_message(info: dict) -> str | None:
    """"fallback triggered: model changed from A to B (reason)", o None si no hubo fallback."""
    if not info.get("fallback"):
        return None
    reason = f" ({info['fallback_reason']})" if info.get("fallback_reason") else ""
    if info.get("fallback_to") is None:
        return f"fallback triggered: {info['fallback_from']} failed and no other model answered{reason}"
    return f"fallback triggered: model changed from {info['fallback_from']} to {info['fallback_to']}{reason}"


class LLMStream:
    """Respuesta que llega de a fragmentos: se recorre con `for`.

    `text` tiene lo recibido hasta el momento y `response` queda disponible al
    terminar. La llamada se hace recién al empezar a recorrerlo; salir del `for`
    antes de tiempo (o llamar a `close()`) corta la conexión.
    """

    def __init__(self, chunks: Generator[str, None, LLMResponse]):
        self._chunks = chunks
        self._parts: list[str] = []
        self.response: LLMResponse | None = None

    @property
    def text(self) -> str:
        return "".join(self._parts)

    def __iter__(self) -> Iterator[str]:
        if self.response is not None:
            return
        try:
            while True:
                try:
                    fragment = next(self._chunks)
                except StopIteration as done:
                    self.response = done.value
                    return
                self._parts.append(fragment)
                yield fragment
        finally:
            self.close()

    def close(self) -> None:
        self._chunks.close()


# ---------------------------------------------------------------------------
# Cliente
# ---------------------------------------------------------------------------
class LLMClient:
    # Estimación conservadora de tokens de entrada antes de llamar
    # (~3 caracteres por token; el español rinde menos que el inglés).
    CHARS_PER_TOKEN = 3

    def __init__(
        self,
        primary: LLMProvider,
        secondary: LLMProvider,
        pricing: dict[str, Price],
        *,
        optional: LLMProvider | None = None,
        system_prompt: str | None = None,
        user_prompt: str | None = None,
        user_escape: bool = False,
        user_datamark: str | None = None,
        max_retries: int = 2,
        backoff_base_s: float = 0.5,
        backoff_max_s: float = 8.0,
        max_cost_per_request_usd: float | None = None,
        budget_usd: float | None = None,
        slow_call_ms: float | None = None,
        circuit_failure_threshold: int = 3,
        circuit_open_s: float = 30.0,
        circuit_half_open_successes: int = 2,
        circuit_max_opens: int = 5,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.perf_counter,
        metrics: MetricsSink | None = None,
        rate_limit_per_minute: float | None = None,
        rate_limit_burst: int = 10,
        rate_limit_max_wait_s: float = 0.0,
    ):
        if primary is None or secondary is None:
            raise ConfigError("se necesitan un proveedor primario y uno secundario")
        # Orden de fallback: primario -> secundario -> opcional (si existe).
        providers = [primary, secondary] + ([optional] if optional is not None else [])
        
        names = [p.name for p in providers]
        if len(set(names)) != len(names):
            raise ConfigError(f"los proveedores deben ser distintos: {names}")
        models = [p.model for p in providers] + [p.options["refusal_fallback_model"] for p in providers
                                                 if p.options.get("refusal_fallback_model")]
        missing = [m for m in dict.fromkeys(models) if m not in pricing]
        if missing:
            # Sin precio no hay control de costo: mejor fallar al arrancar.
            raise ConfigError(f"faltan precios para los modelos: {missing}")
        
        self.primary = primary
        self.secondary = secondary
        self.optional = optional
        self.providers = providers
        self.pricing = pricing
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.backoff_max_s = backoff_max_s
        self.max_cost_per_request_usd = max_cost_per_request_usd
        self.budget_usd = budget_usd
        self.slow_call_ms = slow_call_ms
        # Valida el template al crear el cliente: un template roto rompe al iniciar.
        self._system_template = PromptTemplate(system_prompt) if system_prompt else None
        # Template del mensaje del usuario (prompts .yaml): {ticket} es el texto del usuario.
        self._user_template = PromptTemplate(user_prompt) if user_prompt else None
        if self._user_template and TICKET_VARIABLE not in self._user_template.variables:
            raise ConfigError("el template del usuario tiene que incluir {ticket}")
        self.user_escape = user_escape        # escapar < > & del ticket
        self.user_datamark = user_datamark    # reemplazar sus espacios por esta marca
        self._sleep = sleep
        self._clock = clock
        # Recibe un dict por cada complete()/stream() (p. ej. JsonlMetricsWriter); None: no se registra.
        self.metrics = metrics
        # Límite propio de requests (None: sin límite). from_settings lo activa por defecto.
        self.rate_limiter = (RequestRateLimiter(rate_limit_per_minute, rate_limit_burst,
                                                rate_limit_max_wait_s, clock)
                             if rate_limit_per_minute is not None else None)
        self._slept_s = 0.0          # total esperado (backoff y 429), para medir cada request
        self._rate_limit_waits = 0
        self.spent_usd = 0.0
        self.records: list[CallRecord] = []
        # Rate limit por proveedor: hasta cuándo espera y cuántos 429 seguidos lleva.
        self._cooldown_until: dict[str, float] = {}
        self._rate_limit_strikes: dict[str, int] = {}
        # Un circuit breaker por proveedor, para 5xx, timeouts y errores de red.
        # NTH(redis): guardar en Redis el estado de los circuitos y las esperas por 429,
        # para compartirlo entre procesos y conservarlo al reiniciar la aplicación.
        self._circuits = {p.name: CircuitBreaker(circuit_failure_threshold, circuit_open_s,
                                                 circuit_half_open_successes, circuit_max_opens)
                          for p in providers}

    # -- construcción desde configuración ------------------------------------
    @classmethod
    def from_settings(cls, env: Mapping[str, str], *, source: str | None = None, **overrides) -> "LLMClient":
        """Arma el cliente a partir de un dict CLAVE -> valor (ver .env.example).

        `source` identifica en las métricas quién hace los requests ("cli", "eval", "cli-guard"...).
        `overrides` permite pasar argumentos extra al constructor (p. ej. `sleep` en tests).
        El prompt de sistema siempre sale de prompts/: `overrides` no puede reemplazarlo.
        """
        prompt_file = load_prompt(env)  # si es obligatorio y falta, rompe al iniciar

        def get(key: str, default=None, cast: Callable = str):
            val = env.get(key, "").strip()
            if not val:
                return default
            try:
                return cast(val)
            except ValueError as e:
                raise ConfigError(f"valor inválido para {key}={val!r}") from e

        def as_bool(v: str) -> bool:
            return v.lower() in ("1", "true", "yes", "si", "sí", "on")

        types = provider_types()
        pricing = dict(DEFAULT_PRICING)

        def build_provider(name: str) -> LLMProvider:
            name = name.strip().lower()
            P = name.upper()
            ptype = get(f"{P}_TYPE", name)
            if ptype not in types:
                raise ConfigError(f"tipo de proveedor desconocido: {ptype} (definí {P}_TYPE)")
            
            model = get(f"{P}_MODEL", DEFAULT_MODELS.get(ptype))
            if not model:
                raise ConfigError(f"falta {P}_MODEL")
            
            price_in, price_out = get(f"{P}_PRICE_INPUT", cast=float), get(f"{P}_PRICE_OUTPUT", cast=float)
            if price_in is not None and price_out is not None:
                pricing[model] = Price(price_in, price_out)

            options = {}
            api_key = get(f"{P}_API_KEY")

            if ptype == PROVIDER_ANTHROPIC:
                options["server_fallbacks"] = get(f"{P}_SERVER_FALLBACKS", True, as_bool)
                if effort := get(f"{P}_EFFORT"):
                    options["effort"] = effort
                # Opcional, sin beta: si el modelo rechaza el pedido, reintenta con este.
                if fallback_model := get(f"{P}_REFUSAL_FALLBACK_MODEL"):
                    if fallback_model == model:
                        raise ConfigError(f"{P}_REFUSAL_FALLBACK_MODEL tiene que ser distinto de {P}_MODEL")
                    options["refusal_fallback_model"] = fallback_model
            elif ptype == PROVIDER_OPENAI:
                base_url = get(f"{P}_BASE_URL", GROQ_BASE_URL).rstrip("/")
                options["base_url"] = base_url
                # GROQ_API_KEY solo se envía a Groq, nunca a otra URL.
                if base_url == GROQ_BASE_URL:
                    api_key = get("GROQ_API_KEY") or api_key

            return types[ptype](
                name=name, model=model, api_key=api_key,
                timeout_s=get(f"{P}_TIMEOUT_S", 60.0, float), **options)

        primary = build_provider(get("LLM_PRIMARY_PROVIDER", PROVIDER_ANTHROPIC))
        secondary = build_provider(get("LLM_SECONDARY_PROVIDER", PROVIDER_OPENAI))
        optional_name = get("LLM_OPTIONAL_PROVIDER") ## no disponible aun un tercero, si fuese necesario agregar gemini
        optional = build_provider(optional_name) if optional_name else None

        client_kwargs = dict(
            optional=optional,
            max_retries=get("LLM_MAX_RETRIES", 2, int),
            backoff_base_s=get("LLM_BACKOFF_BASE_S", 0.5, float),
            backoff_max_s=get("LLM_BACKOFF_MAX_S", 8.0, float),
            max_cost_per_request_usd=get("LLM_MAX_COST_PER_REQUEST_USD", None, float),
            budget_usd=get("LLM_BUDGET_USD", None, float),
            slow_call_ms=get("LLM_SLOW_CALL_MS", None, float),
            circuit_failure_threshold=get("LLM_CB_FAILURE_THRESHOLD", 3, int),
            circuit_open_s=get("LLM_CB_OPEN_S", 30.0, float),
            circuit_half_open_successes=get("LLM_CB_HALF_OPEN_SUCCESSES", 2, int),
            circuit_max_opens=get("LLM_CB_MAX_OPENS", 5, int),
            metrics=metrics_from_settings(get(METRICS_FILE_KEY), source),
            rate_limit_per_minute=rate_limit_from_settings(env.get(RATE_LIMIT_KEY, "")),
            rate_limit_burst=get("LLM_RATE_LIMIT_BURST", DEFAULT_RATE_LIMIT_BURST, int),
            rate_limit_max_wait_s=get("LLM_RATE_LIMIT_MAX_WAIT_S", 0.0, float),
        )
        client_kwargs.update(overrides)
        # El prompt siempre sale de prompts/: `overrides` no puede reemplazarlo.
        client_kwargs.update(
            system_prompt=prompt_file.system if prompt_file else None,
            user_prompt=prompt_file.user if prompt_file else None,
            user_escape=prompt_file.escape if prompt_file else False,
            user_datamark=prompt_file.datamark if prompt_file else None)
        return cls(primary, secondary, pricing, **client_kwargs)

    # -- API pública ----------------------------------------------------------
    @property
    def system_prompt(self) -> str | None:
        """Template de sistema en uso, sin completar (solo lectura)."""
        return self._system_template.text if self._system_template else None

    @property
    def system_prompt_variables(self) -> frozenset[str]:
        """Variables que hay que pasar en cada llamada."""
        return self._system_template.variables if self._system_template else frozenset()

    @property
    def user_prompt(self) -> str | None:
        """Template del mensaje del usuario, sin completar (None: el texto va tal cual)."""
        return self._user_template.text if self._user_template else None

    def _render_system(self, variables: Mapping[str, Any] | None) -> str | None:
        # Sin template (system opcional) no hay nada que completar.
        return self._system_template.render(variables) if self._system_template else None

    def _render(self, prompt: str, variables: Mapping[str, Any] | None) -> tuple[str | None, str]:
        """System y mensaje del usuario de un request. {ticket} y {boundary} los completa
        el cliente: {boundary} es aleatorio y el mismo en los dos, para que el texto del
        usuario no pueda adivinar (ni cerrar) el delimitador."""
        variables = dict(variables or {})
        reserved = sorted({TICKET_VARIABLE, BOUNDARY_VARIABLE} & set(variables))
        if reserved:
            raise PromptVariablesError(f"variables reservadas (las completa el cliente): {', '.join(reserved)}")
        system_vars = self._system_template.variables if self._system_template else frozenset()
        user_vars = self._user_template.variables if self._user_template else frozenset()
        auto = {}
        if BOUNDARY_VARIABLE in system_vars | user_vars:
            auto[BOUNDARY_VARIABLE] = secrets.token_hex(6)
        system = (self._system_template.render({**variables, **{k: v for k, v in auto.items() if k in system_vars}})
                  if self._system_template else None)
        if self._user_template is None:
            return system, prompt
        ticket = html.escape(prompt, quote=False) if self.user_escape else prompt
        if self.user_datamark:
            ticket = re.sub(r"\s+", self.user_datamark, ticket.strip())
        values = {k: v for k, v in variables.items() if k in user_vars}
        values.update({k: v for k, v in auto.items() if k in user_vars})
        values[TICKET_VARIABLE] = ticket
        return system, self._user_template.render(values)

    #NTH: idempotencia por id
    def complete(self, prompt: str, *, variables: Mapping[str, Any] | None = None,
                 max_tokens: int = 1024, temperature: float | None = None,
                 provider: str | None = None,
                 response_model: type[BaseModel] | None = None) -> LLMResponse:
        """Pide el mensaje completo, en JSON: `resp.data` tiene el JSON ya parseado.
        Con `response_model` (pydantic), además lo valida y `resp.data` es una
        instancia del modelo. `variables` completa el template de sistema.

        Recorre los proveedores en orden: reintenta los errores transitorios y, si
        un proveedor no responde o la respuesta no es JSON válido o no cumple el
        modelo, pasa al siguiente (sin reintentar en el mismo)."""
        trace = self._trace_start("complete")
        try:
            trace.candidates = self._candidates(provider)
            self._throttle()
            resp = self._complete(prompt, variables, max_tokens, temperature, provider,
                                  response_model, trace.errors)
        except LLMError as e:
            self._trace_end(trace, error=e)
            raise
        self._trace_end(trace, response=resp)
        return resp

    def _complete(self, prompt, variables, max_tokens, temperature, provider, response_model,
                  errors: list[LLMError]) -> LLMResponse:
        system, prompt = self._render(prompt, variables)
        for p in self._providers_to_try(self._candidates(provider), errors):
            price = self.pricing[p.model]
            if not self._within_budget(p, price, prompt, system, max_tokens, errors):
                continue

            resp = self._call_with_retries(p, price, prompt, system, max_tokens, temperature, errors,
                                           response_model)
            if resp is not None:
                return resp
        raise self._final_error(errors)

    def stream(self, prompt: str, *, variables: Mapping[str, Any] | None = None,
               max_tokens: int = 1024, temperature: float | None = None,
               provider: str | None = None) -> LLMStream:
        """Pide la respuesta de a fragmentos. `variables` completa el template de sistema.

        Reintenta y pasa al siguiente proveedor solo ANTES del primer fragmento.
        Después lanza el error, y lo recibido queda en `stream.text`, para no
        mezclar dos respuestas distintas.
        """
        candidates = self._candidates(provider)
        system, prompt = self._render(prompt, variables)  # si faltan variables, falla acá y no al iterar
        return LLMStream(self._traced_stream(candidates, prompt, system, max_tokens, temperature))

    def _traced_stream(self, candidates, prompt, system, max_tokens,
                       temperature) -> Generator[str, None, LLMResponse]:
        # Empieza a medir recién cuando el consumidor empieza a recorrer el stream.
        trace = self._trace_start("stream")
        trace.candidates = candidates
        try:
            self._throttle()
            resp = yield from self._stream(candidates, prompt, system, max_tokens, temperature, trace.errors)
        except LLMError as e:
            self._trace_end(trace, error=e)
            raise
        except GeneratorExit:
            self._trace_end(trace, cancelled=True)
            raise
        self._trace_end(trace, response=resp)
        return resp

    def check_credentials(self) -> list[dict]:
        """Verifica la API key y el modelo de cada proveedor (sin generar tokens). Una
        entrada por proveedor, en orden de fallback: slot, provider, model, status y error.
        status: "ok", "rejected" (la key no sirve), "model_not_found", "config" (no se puede
        usar el proveedor, p. ej. el SDK no importa), "error" (no se pudo verificar: red,
        timeout, 5xx...) o "unchecked" (el proveedor no sabe verificarlo).
        El error de una key rechazada no incluye el mensaje del proveedor: algunos repiten
        parte de la key."""
        out = []
        for slot, p in zip(("primary", "secondary", "optional"), self.providers):
            status, error = "ok", None
            try:
                p.check_credentials()
            except NotImplementedError:
                status = "unchecked"
            except AuthError as e:
                status = "rejected"
                if e.status_code is None:   # nuestro: falta la key o el SDK no la pudo usar
                    error = str(e.args[0])[:200]
                else:
                    error = f"the provider answered HTTP {e.status_code}"
            except ConfigError as e:   # p. ej. el SDK no se puede importar
                status, error = "config", str(e.args[0])[:300]
            except LLMError as e:
                if e.status_code == 400 and re.search(r"api.?key|auth", str(e.args[0]), re.I):
                    # Gemini responde 400 "Invalid Auth key" / API_KEY_INVALID en vez de 401
                    status, error = "rejected", "the provider answered HTTP 400 (invalid key)"
                else:
                    status = "model_not_found" if e.status_code == 404 else "error"
                    error = str(e)[:200]
            except Exception as e:   # un error inesperado del SDK no corta la verificación de los demás
                status, error = "error", f"{type(e).__name__}: {str(e)[:200]}"
            out.append({"slot": slot, "provider": p.name, "model": p.model, "status": status, "error": error})
        return out

    def reset_circuit(self, provider: str) -> None:
        """Cierra el circuito a mano, por ejemplo cuando se agotaron las aperturas."""
        self._candidates(provider)  # valida el nombre
        self._circuits[provider].reset()

    def summary(self) -> dict:
        """Métricas agregadas por proveedor: llamadas, errores, latencias, costo."""
        out: dict = {"spent_usd": round(self.spent_usd, 6), "budget_usd": self.budget_usd, "providers": {}}
        for name in {r.provider for r in self.records}:
            recs = [r for r in self.records if r.provider == name]
            ok = [r for r in recs if r.ok]
            lat = sorted(r.latency_ms for r in ok)
            out["providers"][name] = {
                "calls": len(recs),
                "ok": len(ok),
                "errors": len(recs) - len(ok),
                "latency_ms_avg": round(statistics.fmean(lat), 1) if lat else None,
                "latency_ms_p95": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 1) if lat else None,
                "usage": sum((r.usage for r in ok), Usage()).to_dict(),
                "cost_usd": round(sum(r.cost_usd for r in recs), 6),  # incluye streams cortados
                "circuit": self._circuits[name].state,
            }
        return out

    # -- internos -------------------------------------------------------------
    def _candidates(self, provider: str | None) -> list[LLMProvider]:
        if not provider:
            return self.providers
        candidates = [p for p in self.providers if p.name == provider]
        if not candidates:
            raise ConfigError(f"proveedor desconocido: {provider}")
        return candidates

    def _providers_to_try(self, candidates, errors: list[LLMError]) -> Iterator[LLMProvider]:
        """Entrega los proveedores en orden. Los que dan 429 quedan en espera y,
        si no queda ninguno disponible, espera al primero que se libere y hace
        otra ronda (hasta `max_retries` esperas)."""
        remaining = list(candidates)
        waits = 0
        while True:
            limited = []
            for p in remaining:
                if not self._circuits[p.name].allow(self._clock()):
                    _skip(errors, p.name, "circuit_open", self._circuit_open_error(p))
                    continue
                if self._cooldown_until.get(p.name, 0) > self._clock():
                    limited.append(p)
                    continue
                self._cooldown_until.pop(p.name, None)
                yield p
                if p.name in self._cooldown_until:  # devolvió 429
                    limited.append(p)
            if not limited:
                return
            if waits >= self.max_retries:
                failed = {e.provider for e in errors}
                for p in limited:
                    if p.name not in failed:
                        _skip(errors, p.name, "rate_limited",
                              RateLimitError("en espera por un 429 anterior", provider=p.name))
                return
            self._wait_for_release(limited)
            remaining = limited
            waits += 1

    def _circuit_open_error(self, p: LLMProvider) -> CircuitOpenError:
        retry_after = self._circuits[p.name].circuit_retry_after(self._clock())
        detail = ("se agotaron las aperturas; usar reset_circuit()" if retry_after is None
                  else f"próxima prueba en {retry_after:.1f}s")
        return CircuitOpenError(f"circuito abierto: {detail}", provider=p.name, retry_after_s=retry_after)

    def _record_availability_failure(self, p: LLMProvider, e: LLMError) -> None:
        """Cuentan para el circuito: 5xx, timeouts y errores de red."""
        if isinstance(e, (ProviderUnavailableError, LLMTimeoutError)):
            self._circuits[p.name].record_failure(self._clock())

    def _wait_for_release(self, limited: list[LLMProvider]) -> None:
        first = min(limited, key=lambda p: self._cooldown_until[p.name])
        until = self._cooldown_until[first.name]
        wait = max(until - self._clock(), 0.0)
        if wait > self.backoff_max_s:
            raise RetryAfterTooLongError(
                f"hay que esperar {wait:.1f}s y el máximo configurado es {self.backoff_max_s:.1f}s",
                provider=first.name, status_code=429, retry_after_s=wait)
        log.info("wait_for_release: all providers rate-limited: waiting %.2fs for %s", wait, first.name)
        self._rate_limit_waits += 1
        self._pause(wait)
        for p in limited:
            if self._cooldown_until[p.name] <= until:
                del self._cooldown_until[p.name]

    def _start_cooldown(self, p: LLMProvider, e: RateLimitError) -> None:
        """Con Retry-After espera ese tiempo; sin él, backoff exponencial con jitter."""
        strikes = self._rate_limit_strikes.get(p.name, 0) + 1
        self._rate_limit_strikes[p.name] = strikes
        wait = self._jittered_delay(strikes) if e.retry_after_s is None else max(e.retry_after_s, 0.0)
        self._cooldown_until[p.name] = self._clock() + wait

    def _within_budget(self, p, price, prompt, system, max_tokens, errors: list[LLMError]) -> bool:
        try:
            self._check_budget(p, price, prompt, system, max_tokens)
        except BudgetExceededError as e:
            log.warning("BudgetExceededError: %s", e)
            _skip(errors, p.name, "budget", e)
            return False  # quizá el siguiente proveedor es más barato
        return True

    @staticmethod
    def _final_error(errors: list[LLMError]) -> LLMError:
        if errors and all(isinstance(e, BudgetExceededError) for e in errors):
            return errors[0]
        if errors and all(isinstance(e, CircuitOpenError) for e in errors):
            # El que antes vuelve a estar disponible; None (agotado) va al final.
            return min(errors, key=lambda e: float("inf") if e.retry_after_s is None else e.retry_after_s)
        return AllProvidersFailedError(errors)

    def _estimate_input(self, prompt: str, system: str | None) -> int:
        return (len(prompt) + len(system or "")) // self.CHARS_PER_TOKEN + 1

    def _check_budget(self, p: LLMProvider, price: Price, prompt: str,
                      system: str | None, max_tokens: int) -> None:
        # Peor caso: el modelo usa todos los max_tokens de salida.
        est_in = self._estimate_input(prompt, system)
        worst = price.cost(Usage(input_tokens=est_in, output_tokens=max_tokens))

        if self.max_cost_per_request_usd is not None and worst > self.max_cost_per_request_usd:
            raise BudgetExceededError(
                f"costo estimado ${worst:.4f} > máximo por request ${self.max_cost_per_request_usd:.4f}",
                provider=p.name)
        if self.budget_usd is not None and self.spent_usd + worst > self.budget_usd:
            raise BudgetExceededError(
                f"gastado ${self.spent_usd:.4f} + estimado ${worst:.4f} > presupuesto ${self.budget_usd:.4f}",
                provider=p.name)

    def _call_with_retries(self, p, price, prompt, system, max_tokens, temperature,
                           errors: list[LLMError],
                           response_model: type[BaseModel] | None = None) -> LLMResponse | None:
        for attempt in range(1, self.max_retries + 2):
            t0 = self._clock()
            try:
                raw = p.complete(prompt, system=system, max_tokens=max_tokens, temperature=temperature)
            except LLMError as e:
                if self._should_retry(p, e, attempt, t0, errors):
                    continue
                return None
            try:
                data = parse_json_response(raw.text, p.name)
                if response_model is not None:
                    data = validate_response(data, response_model, raw.text, p.name)
            except InvalidJSONResponseError as e:  # incluye InvalidResponseSchemaError
                self._record_invalid_json(p, raw, attempt, t0, e)
                errors.append(e)
                return None  # el modelo respondió, pero mal: se prueba el siguiente proveedor
            return self._on_success(p, raw, attempt, t0, data)
        return None  # inalcanzable

    def _record_invalid_json(self, p, raw: RawCompletion, attempt: int, t0: float,
                             e: InvalidJSONResponseError) -> None:
        """La respuesta se factura aunque no sirva. El proveedor está disponible, así que
        cuenta como éxito para el circuito."""
        latency = (self._clock() - t0) * 1000
        model = raw.model if raw.model in self.pricing else p.model
        cost = self._cost(p, raw, model)
        self.spent_usd += cost
        self._circuits[p.name].record_success()
        self.records.append(CallRecord(p.name, model, False, latency, attempt, raw.usage, cost, str(e),
                                       error_type=type(e).__name__, decision="next_provider"))
        log.warning("%s -> moving to the next provider (cost $%.6f)", e, cost)

    def _stream(self, candidates, prompt, system, max_tokens, temperature,
                errors: list[LLMError] | None = None) -> Generator[str, None, LLMResponse]:
        errors = _RequestErrors() if errors is None else errors
        for p in self._providers_to_try(candidates, errors):
            price = self.pricing[p.model]
            if not self._within_budget(p, price, prompt, system, max_tokens, errors):
                continue

            for attempt in range(1, self.max_retries + 2):
                t0 = self._clock()
                sent: list[str] = []
                completion = None
                chunks = p.stream(prompt, system=system, max_tokens=max_tokens, temperature=temperature)
                try:
                    for chunk in chunks:
                        if chunk.completion is not None:
                            completion = chunk.completion
                        if chunk.text:
                            sent.append(chunk.text)
                            yield chunk.text
                    if completion is None:
                        raise ProviderUnavailableError("el stream terminó sin respuesta final",
                                                       provider=p.name)
                except LLMError as e:
                    if sent:  # el consumidor ya recibió texto: no se puede cambiar de respuesta
                        e.provider = e.provider or p.name
                        self._record_availability_failure(p, e)
                        self._record_partial(p, price, prompt, system, sent, attempt, t0, str(e), e)
                        raise
                    if self._should_retry(p, e, attempt, t0, errors):
                        continue
                    break
                except GeneratorExit:  # el consumidor cortó el stream
                    self._record_partial(p, price, prompt, system, sent, attempt, t0,
                                         "stream cancelado por el consumidor")
                    raise
                finally:
                    chunks.close()
                return self._on_success(p, completion, attempt, t0)
        raise self._final_error(errors)

    def _should_retry(self, p, e: LLMError, attempt: int, t0: float, errors: list[LLMError]) -> bool:
        """Registra el error. True: reintentar; False: pasar al siguiente proveedor."""
        e.provider = e.provider or p.name
        latency = (self._clock() - t0) * 1000 #milisegundos

        rec = CallRecord(p.name, p.model, False, latency, attempt, error=str(e),
                         error_type=type(e).__name__, status_code=e.status_code, decision="next_provider")
        self.records.append(rec)
        if isinstance(e, RateLimitError):  # no se reintenta acá: primero se prueba otro proveedor
            self._start_cooldown(p, e)
            log.warning("%s -> on hold, moving to the next provider", e)
            errors.append(e)
            return False
        self._record_availability_failure(p, e)
        if self._circuits[p.name].state != CIRCUIT_CLOSED:  # abierto o prueba fallida: no insistir
            log.warning("%s -> circuit %s, moving to the next provider", e, self._circuits[p.name].state)
            errors.append(e)
            return False
        if e.retryable and attempt <= self.max_retries:
            delay = self._backoff(attempt, e)
            log.info("should_retry: %s -> retry %d in %.2fs", e, attempt, delay)
            rec.decision = "retry"
            self._pause(delay)
            return True
        log.warning("%s -> moving to the next provider", e)
        errors.append(e)
        return False

    def _on_success(self, p, raw: RawCompletion, attempt: int, t0: float, data: Any = None) -> LLMResponse:
        self._cooldown_until.pop(p.name, None)
        self._rate_limit_strikes.pop(p.name, None)
        self._circuits[p.name].record_success()
        latency = (self._clock() - t0) * 1000
        model = raw.model if raw.model in self.pricing else p.model
        cost = self._cost(p, raw, model)
        self.spent_usd += cost
        self.records.append(CallRecord(p.name, model, True, latency, attempt, raw.usage, cost))
        if self.slow_call_ms and latency > self.slow_call_ms:
            log.warning("[%s] slow call: %.0f ms (threshold %.0f ms)", p.name, latency, self.slow_call_ms)
        log.info("success llm response: [%s/%s] %.0f ms, %d in + %d out tokens, $%.6f", p.name, model, latency,
                 raw.usage.input_tokens, raw.usage.output_tokens, cost)
        return LLMResponse(raw.text, p.name, model, raw.usage, cost, latency, attempt,
                           raw.stop_reason, raw.id, data=data, raw=raw.raw,
                           fallback_reason=raw.fallback_reason if model != p.model else None)

    def _cost(self, p, raw: RawCompletion, model: str) -> float:
        if raw.billed is None:
            return self.pricing[model].cost(raw.usage)
        # Varios intentos: cada uno al precio de su modelo.
        return sum(self.pricing[m if m in self.pricing else p.model].cost(u) for m, u in raw.billed)

    def _record_partial(self, p, price, prompt, system, sent: list[str], attempt: int,
                        t0: float, error: str, exc: LLMError | None = None) -> None:
        """Un stream cortado no informa tokens, pero se factura: se suma una estimación."""
        latency = (self._clock() - t0) * 1000
        output = len("".join(sent)) // self.CHARS_PER_TOKEN + 1
        usage = Usage(input_tokens=self._estimate_input(prompt, system), output_tokens=output)
        cost = price.cost(usage)
        self.spent_usd += cost
        self.records.append(CallRecord(p.name, p.model, False, latency, attempt, usage, cost, error,
                                       error_type=type(exc).__name__ if exc else "Cancelled",
                                       status_code=exc.status_code if exc else None))
        message = error if error.startswith("[") else f"[{p.name}] {error}"  # los LLMError ya traen el proveedor
        log.warning("%s (estimated cost $%.6f)", message, cost)

    def _throttle(self) -> None:
        """Límite propio del cliente: espera su turno o rechaza, antes de llamar a nadie."""
        if self.rate_limiter is None:
            return
        try:
            wait = self.rate_limiter.acquire()
        except RequestRateLimitedError as e:
            log.warning("RequestRateLimitedError: %s", e)
            raise
        if wait > 0:
            log.info("rate limiter: client limit: waiting %.2fs before the request", wait)
            self._pause(wait)

    def _pause(self, seconds: float) -> None:
        self._slept_s += seconds
        self._sleep(seconds)

    # -- métricas por request ---------------------------------------------------
    def _trace_start(self, kind: str) -> _Trace:
        return _Trace(kind, datetime.now(timezone.utc), self._clock(), len(self.records), self._slept_s,
                      self._rate_limit_waits,
                      {n: (c.state, c.opened_at) for n, c in self._circuits.items()})

    def _trace_end(self, trace: _Trace, *, response: LLMResponse | None = None,
                   error: LLMError | None = None, cancelled: bool = False) -> None:
        if message := fallback_message(self._fallback_info(trace, response)):
            log.warning("%s", message)
        if self.metrics is None:
            return
        try:
            self.metrics(self._metrics_record(trace, response, error, cancelled))
        except Exception:  # las métricas nunca rompen un request
            log.exception("could not record the request metrics")

    def _metrics_record(self, trace: _Trace, response: LLMResponse | None, error: LLMError | None,
                        cancelled: bool) -> dict:
        attempts = self.records[trace.first_record:]
        tried = list(dict.fromkeys(r.provider for r in attempts))
        usage = sum((r.usage for r in attempts), Usage())
        circuits = {n: {"before": trace.circuits[n][0], "after": c.state}
                    for n, c in self._circuits.items()}
        opened = [n for n, c in self._circuits.items()
                  if c.state == CIRCUIT_OPEN and c.opened_at != trace.circuits[n][1]]
        skipped = trace.errors.skipped
        return {
            "timestamp": trace.started.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "request_id": uuid.uuid4().hex,
            "kind": trace.kind,
            "status": "ok" if response is not None else ("cancelled" if cancelled else "error"),
            "provider": response.provider if response else None,
            "model": response.model if response else None,
            # Suma de todos los intentos (los fallidos que se facturaron también cuentan).
            "tokens": _tokens(usage),
            "latency_s": round(self._clock() - trace.t0, 3),
            "cost_usd": round(sum(r.cost_usd for r in attempts), 8),
            "cost_usd_breakdown": self._cost_breakdown(attempts),
            "providers_tried": tried,
            # fallback, fallback_from (el modelo que tenía que responder), fallback_to (el que
            # respondió) y fallback_reason (el error o rechazo que lo provocó)
            **self._fallback_info(trace, response),
            "attempts_total": len(attempts),
            "retries": len(attempts) - len(tried),   # reintentos en el mismo proveedor
            "rate_limit_waits": self._rate_limit_waits - trace.waits,
            "waited_s": round(self._slept_s - trace.slept_s, 3),
            "circuit_opened": opened,
            "circuits": circuits,
            "skipped": skipped,
            "attempts": [r.to_metrics() for r in attempts],
            "error": None if error is None else {"type": type(error).__name__, "message": str(error)},
        }

    def _fallback_info(self, trace: _Trace, response: LLMResponse | None) -> dict:
        """Hubo fallback si se probó más de un proveedor, se salteó alguno o respondió otro
        modelo del mismo proveedor (rechazo de Anthropic). El "de" es el primer proveedor del
        request y el "a", el que respondió."""
        attempts = self.records[trace.first_record:]
        tried = {r.provider for r in attempts}
        first = trace.candidates[0] if trace.candidates else None
        start = _label(first.name, first.model) if first else None
        end = _label(response.provider, response.model) if response else None
        fallback = len(tried) > 1 or bool(trace.errors.skipped) or (response is not None and end != start)
        if not fallback:
            return {"fallback": False, "fallback_from": None, "fallback_to": None, "fallback_reason": None}
        if trace.errors:
            e = trace.errors[0]
            reason = f"{type(e).__name__}" + (f" {e.status_code}" if e.status_code else "")
        else:
            reason = response.fallback_reason if response else None
        return {"fallback": True, "fallback_from": start, "fallback_to": end, "fallback_reason": reason}

    def _cost_breakdown(self, attempts: list[CallRecord]) -> dict:
        """Costo de los intentos separado en prompt (entrada, incluida la caché) y completion
        (salida). completion = tokens de salida x precio de salida; prompt = el resto."""
        models = {p.name: p.model for p in self.providers}
        total = sum(r.cost_usd for r in attempts)
        completion = 0.0
        for r in attempts:
            price = self.pricing.get(r.model) or self.pricing.get(models.get(r.provider))
            if price is not None:
                completion += r.usage.output_tokens * price.output_per_mtok / 1_000_000
        completion = min(completion, total)
        return {"prompt": round(total - completion, 8), "completion": round(completion, 8),
                "total": round(total, 8)}

    def _backoff(self, attempt: int, err: LLMError) -> float:
        # Errores transitorios que no son 429: si el server manda Retry-After, se respeta (con tope).
        delay = self._jittered_delay(attempt)
        if err.retry_after_s:
            delay = max(delay, err.retry_after_s)
        return min(delay, self.backoff_max_s)

    def _jittered_delay(self, attempt: int) -> float:
        """Backoff exponencial con jitter, sin superar `backoff_max_s`."""
        avoidOverflow = 32 #nro random, en caso que attempt sea muy alto evitar overflow, el -1 es para iniciar en backoff_base_s
        delay = min(self.backoff_base_s * 2 ** (min(attempt, avoidOverflow) - 1), self.backoff_max_s)
        return random.uniform(delay / 2, delay) #misma probabilidad, se obtiene random entre delay/2 y delay

