"""Un request de soporte de punta a punta: sanitizador -> evaluador -> categorizador -> juez.

    pipeline = TicketPipeline.from_settings(settings, source="cli")
    result = pipeline.run(ticket, variables)
    result.output    # lo que se devuelve: respuesta + modelo, latencia, costo, fallback...
    result.status    # "ok", "needs_review", "rejected" o "error"

Cada `run()` escribe UNA fila en src/llm/metrics/result.jsonl con la latencia y el costo totales
y desglosados por LLM (categorizador, evaluador, juez), las confianzas, y el error o el
rechazo con quién lo generó. Los LLM ya no escriben filas sueltas: el detalle de cada
uno (intentos, reintentos, circuitos) va dentro de la fila, en `calls`.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Mapping

from .client.client import DEFAULT_MAX_TOKENS, LLMClient, fallback_message
from .client.errors import LLMError, UnsafeInputError, UnsafeOutputError
from .guardrails.judge import ResponseJudge
from .guardrails.sanitizer import InputSanitizer
from .guardrails.role_settings import int_setting, temperature_setting
from .guardrails.schemas import RespuestaTicket
from .metrics import METRICS_FILE_KEY, MetricsSink, metrics_from_settings

log = logging.getLogger("llm.pipeline")

# Nombre de cada LLM en la salida y en las métricas. "evaluator" es el guard de entrada.
CATEGORIZER, EVALUATOR, JUDGE, JUDGE_SAFETY = "categorizer", "evaluator", "judge", "judge_safety"

# Quién rechazó el request.
REJECTED_BY = {
    ("input", "blocklist"): "sanitizer_local",   # lista negra, sin LLM
    ("input", "guard"): "evaluator_llm",         # LLM evaluador del texto del usuario
    ("output", "local"): "judge_local",          # chequeo local del juez, sin LLM
    ("output", "judge"): "judge_llm",            # LLM juez
}

CREDENTIAL_ROLE = {CATEGORIZER: "categorizer", EVALUATOR: "evaluator (guard)", JUDGE: "confidence judge",
                   JUDGE_SAFETY: "safety judge"}

STATUS_OK, STATUS_REVIEW, STATUS_REJECTED, STATUS_ERROR = "ok", "needs_review", "rejected", "error"

# Lo que se devuelve como answer cuando se rechaza un pedido (entrada o salida): un mensaje
# seguro y genérico, fijo en el código (no es configurable); el motivo va en `rejected`.
REJECTION_MESSAGE = ("No podemos procesar este pedido porque no cumple las políticas de uso del "
                     "servicio. Si creés que es un error, escribinos de nuevo con el detalle del problema.")

# max_tokens y temperatura del categorizador (los del evaluador y el juez tienen sus propias keys).
MAX_TOKENS_KEY = "LLM_MAX_TOKENS"
TEMPERATURE_KEY = "LLM_TEMPERATURE"


def categorizer_options(settings: Mapping[str, str]) -> dict:
    """max_tokens (1024 por defecto) y temperatura (vacía: la del proveedor) del categorizador."""
    return {"max_tokens": int_setting(settings, MAX_TOKENS_KEY, DEFAULT_MAX_TOKENS),
            "temperature": temperature_setting(settings, TEMPERATURE_KEY, None)}


@dataclass
class PipelineResult:
    status: str
    output: dict
    metrics: dict
    error: LLMError | None = None            # el error o el rechazo, si hubo
    juicio: Any = None                       # JuicioConfianza, si el juez está prendido

    @property
    def rejected_by(self) -> str | None:
        return (self.output.get("rejected") or {}).get("by")


def error_output(error: LLMError, llm: str | None = None) -> dict:
    """Salida de un request que no llegó a correr (p. ej. configuración inválida)."""
    return {"answer": None, "confidence": None, "category": None, "actions": None, "model": None,
            "latency_s": None, "cost_usd": 0.0, "fallback": None,
            "error": {"llm": llm, "type": type(error).__name__, "message": str(error)}, "rejected": None}


def fallback_output(call: dict | None) -> dict | None:
    """None si el categorizador no tuvo fallback. Si lo tuvo: de qué modelo a cuál
    ("proveedor:modelo"), por qué y el mensaje para mostrar. `to` es None si ningún
    otro modelo respondió."""
    if not call or not call.get("fallback"):
        return None
    return {"from": call.get("fallback_from"), "to": call.get("fallback_to"),
            "reason": call.get("fallback_reason"), "message": fallback_message(call)}


def _sum(values) -> float | None:
    values = [v for v in values if v is not None]
    return round(sum(values), 8) if values else None


class TicketPipeline:
    """`metrics`: dónde se escribe la fila de cada request (None: no se escribe).
    `max_tokens` / `temperature`: los del categorizador (None: la temperatura del proveedor)."""

    def __init__(self, client: LLMClient, sanitizer: InputSanitizer | None = None,
                 judge: ResponseJudge | None = None, *, metrics: MetricsSink | None = None,
                 max_tokens: int = DEFAULT_MAX_TOKENS, temperature: float | None = None,
                 clock: Callable[[], float] = time.perf_counter):
        self.client = client
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.sanitizer = sanitizer or InputSanitizer()
        self.judge = judge or ResponseJudge()
        self.metrics = metrics
        self._clock = clock
        self._calls: dict[str, list[dict]] = {}
        # Cada LLM le pasa su registro al pipeline, que arma una sola fila por request.
        for role, llm in self.llms().items():
            llm.metrics = self._collector(role)

    @classmethod
    def from_settings(cls, settings: Mapping[str, str], *, source: str | None = None) -> "TicketPipeline":
        client = LLMClient.from_settings(settings, source=source)
        sanitizer = InputSanitizer.from_settings(settings, source=f"{source}-guard" if source else None)
        judge = ResponseJudge.from_settings(settings, source=f"{source}-judge" if source else None)
        return cls(client, sanitizer, judge, metrics=metrics_from_settings(settings.get(METRICS_FILE_KEY), source),
                   **categorizer_options(settings))

    def llms(self) -> dict[str, LLMClient]:
        llms = {CATEGORIZER: self.client, EVALUATOR: self.sanitizer.guard,
                JUDGE: self.judge.judge, JUDGE_SAFETY: self.judge.safety}
        return {role: llm for role, llm in llms.items() if llm is not None}

    def _collector(self, role: str) -> MetricsSink:
        return lambda record: self._calls.setdefault(role, []).append(record)

    def check_credentials(self) -> dict[str, list[dict]]:
        """Verifica la API key y el modelo de cada proveedor de cada LLM (sin generar
        tokens) y deja un log por cada uno. Devuelve {rol: client.check_credentials()}."""
        results, seen = {}, set()
        for role, llm in self.llms().items():
            if id(llm) in seen:
                continue
            seen.add(id(llm))
            results[role] = llm.check_credentials()
            for c in results[role]:
                what = f"{CREDENTIAL_ROLE[role]} · {c['slot']} {c['provider']}:{c['model']}"
                if c["status"] == "ok":
                    log.info("check_credentials: credentials OK: %s", what)
                elif c["status"] == "unchecked":
                    log.info("check_credentials: credentials not checked: %s (the provider does not support it)", what)
                elif c["status"] == "rejected":
                    log.error("check_credentials: credentials REJECTED: %s -> %s", what, c["error"])
                elif c["status"] == "config":
                    log.error("check_credentials: provider cannot be used: %s -> %s", what, c["error"])
                elif c["status"] == "model_not_found":
                    log.error("check_credentials: credentials OK but the MODEL DOES NOT EXIST: %s -> %s", what, c["error"])
                else:
                    log.warning("check_credentials: credentials not checked: %s -> %s", what, c["error"])
        return results

    def summary(self) -> dict:
        """Métricas acumuladas de cada LLM (client.summary() de cada uno)."""
        return {role: llm.summary() for role, llm in self.llms().items()}

    def context(self, provider: str | None = None) -> dict:
        """Con qué se corre cada LLM: proveedores y modelos (en orden de fallback),
        max_tokens, temperatura y umbrales. None: ese LLM está apagado. `provider`: el
        proveedor forzado del categorizador, si lo hay."""
        def models(llm: LLMClient, only: str | None = None) -> list[str]:
            return [f"{p.name}:{p.model}" for p in llm.providers if only is None or p.name == only]

        guard, judge = self.sanitizer.guard, self.judge
        return {
            CATEGORIZER: {"models": models(self.client, provider), "fallback": provider is None,
                          "max_tokens": self.max_tokens, "temperature": self.temperature},
            EVALUATOR: None if guard is None else {
                "models": models(guard), "max_tokens": self.sanitizer.max_tokens,
                "temperature": self.sanitizer.temperature, "threshold": self.sanitizer.threshold,
                "thresholds": self.sanitizer.thresholds},
            # Confianza y seguridad usan los mismos proveedores (LLM_JUDGE_*).
            JUDGE: None if not judge.active else {
                "models": models(judge.judge or judge.safety), "max_tokens": judge.max_tokens,
                "temperature": judge.temperature, "confidence": judge.enabled,
                "min_confidence": judge.min_confidence, "safety": judge.safety is not None,
                "safety_threshold": judge.safety_threshold, "safety_thresholds": judge.safety_thresholds},
        }

    # -- un request ----------------------------------------------------------------------
    def run(self, ticket: str, variables: Mapping[str, Any], *, max_tokens: int | None = None,
            provider: str | None = None, on_text: Callable[[str], None] | None = None) -> PipelineResult:
        """Corre el request completo. Nunca lanza LLMError: el error o el rechazo quedan
        en el resultado. `max_tokens`: None usa el del pipeline. Con `on_text` usa
        streaming: el texto se manda a `on_text` a medida que llega, sin validar ni
        pasar por el juez."""
        max_tokens = self.max_tokens if max_tokens is None else max_tokens
        self._calls = {}
        started, t0 = datetime.now(timezone.utc), self._clock()
        r = juicio = error = None
        stage = EVALUATOR
        status = STATUS_OK
        try:
            prompt = self.sanitizer.validate(ticket)
            stage = CATEGORIZER
            if on_text is not None:
                stream = self.client.stream(prompt, variables=variables, max_tokens=max_tokens,
                                            temperature=self.temperature, provider=provider)
                for text in stream:
                    on_text(text)
                r = stream.response
            else:
                r = self.client.complete(prompt, variables=variables, max_tokens=max_tokens,
                                         temperature=self.temperature, provider=provider,
                                         response_model=RespuestaTicket)
                if self.judge.safety is not None:  # antes de devolver nada
                    stage = JUDGE_SAFETY
                    # El system prompt solo lo usa el chequeo local; el LLM juez ve answer y actions.
                    self.judge.check_safety(r.data, system_prompt=self.client.system_prompt)
                if self.judge.enabled:
                    stage = JUDGE
                    juicio = self.judge.evaluate(prompt, r.data)  # ticket + category, answer y actions
                    if self.judge.needs_review(juicio):
                        status = STATUS_REVIEW
        except (UnsafeInputError, UnsafeOutputError) as e:
            error, status = e, STATUS_REJECTED
        except LLMError as e:
            error, status = e, STATUS_ERROR

        output = self._output(r, juicio, error, stage)
        metrics = self._metrics_row(started, t0, status, r, juicio, output)
        self._write(metrics)
        return PipelineResult(status, output, metrics, error, juicio)

    # -- salida y métricas -----------------------------------------------------------------
    def _call(self, role: str) -> dict | None:
        calls = self._calls.get(role)
        return calls[-1] if calls else None

    def _output(self, r, juicio, error: LLMError | None, stage: str) -> dict:
        data = r.data if r is not None and isinstance(r.data, RespuestaTicket) else None
        unsafe = isinstance(error, UnsafeOutputError)
        rejected = isinstance(error, (UnsafeInputError, UnsafeOutputError))
        cat = self._call(CATEGORIZER)
        out = {
            # Si se rechazó, el answer es un mensaje seguro y genérico; la respuesta insegura
            # no se devuelve (category y confidence sí: no son sensibles).
            "answer": REJECTION_MESSAGE if rejected else (None if data is None else data.answer),
            "confidence": None if data is None else (juicio.confidence if juicio is not None else data.confidence),
            "category": None if data is None else data.category,
            "actions": None if data is None or unsafe else data.actions,
            "model": r.model if r is not None else None,
            "latency_s": cat["latency_s"] if cat else None,       # del LLM categorizador
            "cost_usd": _sum(c.get("cost_usd") for calls in self._calls.values() for c in calls) or 0.0,
            # None, o de qué modelo a cuál cambió el categorizador y por qué
            "fallback": fallback_output(cat),
        }
        if self.judge.enabled:
            # Baja confianza del juez (o categoría incorrecta): lo decide una persona.
            out["needs_review"] = None if juicio is None else self.judge.needs_review(juicio)
        if self.judge.safety is not None:
            out["unsafe_output"] = unsafe if (unsafe or self._call(JUDGE_SAFETY)) else None
        out["error"] = None
        out["rejected"] = None
        if rejected:
            side = "input" if isinstance(error, UnsafeInputError) else "output"
            out["rejected"] = {"by": REJECTED_BY[(side, error.source)], "category": error.category,
                               "reason": str(error)}
        elif error is not None:
            out["error"] = {"llm": stage, "type": type(error).__name__, "message": str(error)}
        return out

    def _metrics_row(self, started: datetime, t0: float, status: str, r, juicio, output: dict) -> dict:
        cat, ev = self._call(CATEGORIZER), self._call(EVALUATOR)
        judges = [c for c in (self._call(JUDGE), self._call(JUDGE_SAFETY)) if c]
        data = r.data if r is not None and isinstance(r.data, RespuestaTicket) else None
        return {
            "timestamp": started.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "request_id": uuid.uuid4().hex,
            "status": status,
            "latency_s": {
                "total": round(self._clock() - t0, 3),
                CATEGORIZER: cat["latency_s"] if cat else None,
                EVALUATOR: ev["latency_s"] if ev else None,
                JUDGE: round(sum(c["latency_s"] for c in judges), 3) if judges else None,
            },
            "provider": r.provider if r is not None else None,
            "model": r.model if r is not None else None,
            CATEGORIZER: None if cat is None else {
                # error: algún intento falló (aunque después respondiera otro proveedor)
                "error": cat["status"] != "ok" or any(not a["ok"] for a in cat["attempts"]),
                "fallback": cat["fallback"],
                "fallback_from": cat.get("fallback_from"),
                "fallback_to": cat.get("fallback_to"),
                "fallback_reason": cat.get("fallback_reason"),
                "tokens": cat["tokens"],
                "cost_usd": cat["cost_usd_breakdown"],
            },
            "cost_usd": {
                "total": output["cost_usd"],
                CATEGORIZER: cat["cost_usd"] if cat else None,
                EVALUATOR: ev["cost_usd"] if ev else None,
                JUDGE: _sum(c["cost_usd"] for c in judges),
            },
            "confidence": {
                CATEGORIZER: data.confidence if data is not None else None,
                JUDGE: juicio.confidence if juicio is not None else None,
            },
            "unsafe_output": output.get("unsafe_output"),
            "error": output["error"],
            "rejected": output["rejected"],
            # Detalle de cada LLM: intentos, reintentos, circuitos, esperas...
            "calls": {role: self._call(role) for role in (CATEGORIZER, EVALUATOR, JUDGE, JUDGE_SAFETY)
                      if self._call(role)},
        }

    def _write(self, row: dict) -> None:
        if self.metrics is None:
            return
        try:
            self.metrics(row)
        except Exception:  # las métricas nunca rompen un request
            log.exception("could not record the request metrics")
