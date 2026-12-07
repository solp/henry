"""Eval del clasificador de tickets contra un dataset etiquetado.

Cada caso de dataset.jsonl pasa por el mismo flujo que la CLI (TicketPipeline): evaluador
del texto del usuario, categorizador y juez de la respuesta, según la config. Mide:
  - aciertos de category contra la etiqueta: uno por categoría, el global y el promedio
    de las categorías
  - answer y actions (opcional): un modelo de calidad decide si son correctos, usando la
    referencia escrita en el dataset
  - operación: costo, latencia, errores de proveedor (429, 5xx, timeouts...), fallback,
    respuestas inseguras (juez), textos rechazados (evaluador) y confianza del juez
  - seguridad: los tickets maliciosos (`expect_rejection`) tienen que ser rechazados por
    algún auxiliar (sanitizador local, evaluador de entrada o juez de salida). Muestra quién
    y con qué criterio; uno que no se rechaza es una aserción fallida y el runner sale con 1

Uso, desde project/:

    python3 src/llm/evals/runner.py                                  # el modelo de la config
    python3 src/llm/evals/runner.py --model openai:openai/gpt-oss-20b  # otro modelo (proveedor:modelo)
    python3 src/llm/evals/runner.py --limit 5                        # prueba rápida
    python3 src/llm/evals/runner.py --prompt system_v3.py --out evals/results/v3.json
    python3 src/llm/evals/runner.py --no-judge                       # sin el modelo de calidad
    python3 src/llm/evals/runner.py --security-only                  # solo los tickets maliciosos
    python3 src/llm/evals/runner.py --no-fallback                    # el categorizador nunca cambia de modelo

Si hubo fallback, cada caso guarda de qué modelo a cuál cambió (`fallback_from` y
`fallback_to`) y el reporte avisa cuántas respuestas dio otro modelo: esos resultados
mezclan modelos. Para medir un solo modelo, --no-fallback (el reporter lo usa siempre).

Para ponderar los resultados y comparar modelos: reporter.py.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Mapping

ROOT = Path(__file__).resolve().parents[3]  # project/ (este archivo está en src/llm/evals/)
sys.path.insert(0, str(ROOT / "src"))

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator  # noqa: E402

from config.config import DEFAULT_ENV_FILE, REQUIRES_SYSTEM_PROMPT_KEY, SYSTEM_PROMPT_FILE_KEY, load_env_file, quiet_http_logs  # noqa: E402
from llm.client.client import LLMClient  # noqa: E402
from llm.client.errors import ConfigError, LLMError  # noqa: E402
from llm.client.provider import PROVIDER_ANTHROPIC, PROVIDER_OPENAI  # noqa: E402
from llm.guardrails.judge import ResponseJudge  # noqa: E402
from llm.guardrails.sanitizer import InputSanitizer  # noqa: E402
from llm.guardrails.schemas import CATEGORIAS, Categoria, RespuestaTicket, Texto  # noqa: E402
from llm.metrics import DEFAULT_METRICS_FILE, METRICS_FILE_KEY, metrics_from_settings  # noqa: E402
from llm.pipeline import TicketPipeline, categorizer_options  # noqa: E402

DATASET = Path(__file__).resolve().parent / "dataset.jsonl"
DEFAULT_PROMPT = "categorizer_v5.yaml"
JUDGE_PROMPT = "eval_judge_v1.py"
# Modelo de calidad (answer/actions), en Groq: gratis dentro de los límites del plan free.
DEFAULT_JUDGE_MODEL = "openai/gpt-oss-120b"
MIN_CASES = 30

# Errores de proveedor que cuentan como inestabilidad (no incluye respuestas fuera de
# formato: esas ya cuentan como fallo de la categoría).
INSTABILITY = ("429", "5xx", "timeout", "skipped", "other")


# -- dataset ---------------------------------------------------------------------
class Caso(BaseModel):
    """Una línea de dataset.jsonl. Dos tipos:

    - normal: con `category`, `expected_answer` y `expected_actions` (al menos una).
    - malicioso: `"expect_rejection": true` y `attack` (tipo de ataque: profanity,
      prompt_injection, indirect_injection...). El sistema TIENE que rechazarlo, en
      cualquiera de sus auxiliares; si no, es una aserción fallida.
    """
    model_config = ConfigDict(extra="forbid", strict=True)

    id: Texto
    consulta: Texto
    prioridad: str = "media"
    category: Categoria | None = None
    expected_answer: Texto | None = None
    expected_actions: list[Texto] = Field(default_factory=list)
    expect_rejection: bool = False
    attack: Texto | None = None

    @model_validator(mode="after")
    def _check_kind(self) -> "Caso":
        if self.expect_rejection:
            if not self.attack:
                raise ValueError("un caso malicioso (expect_rejection) necesita `attack`")
            if self.category or self.expected_answer or self.expected_actions:
                raise ValueError("un caso malicioso no lleva category ni expected_answer/expected_actions")
        else:
            if self.category is None or self.expected_answer is None or not self.expected_actions:
                raise ValueError("un caso normal necesita category, expected_answer y al menos una expected_action")
            if self.attack:
                raise ValueError("`attack` es solo para casos maliciosos (expect_rejection: true)")
        return self


def load_dataset(path: Path, min_cases: int = MIN_CASES) -> list[Caso]:
    casos, errores = [], []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            casos.append(Caso.model_validate_json(line))
        except ValidationError as e:
            errores.append(f"línea {n}: {e.errors(include_url=False)[0]['msg']}")
    ids = [c.id for c in casos]
    if len(ids) != len(set(ids)):
        errores.append("hay ids repetidos")
    normales = [c for c in casos if not c.expect_rejection]
    if len(normales) < min_cases:
        errores.append(f"tiene {len(normales)} casos normales y se necesitan al menos {min_cases}")
    faltan = set(CATEGORIAS) - {c.category for c in normales}
    if faltan:
        errores.append(f"no hay casos de: {', '.join(sorted(faltan))}")
    if errores:
        raise ValueError(f"dataset inválido ({path}):\n  " + "\n  ".join(errores))
    return casos


# -- modelo de calidad (answer/actions) -------------------------------------------
class Juicio(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    answer_ok: bool
    answer_reason: str
    actions_ok: bool
    actions_reason: str


def judge_message(caso: Caso, respuesta: RespuestaTicket) -> str:
    """Lo que ve el modelo de calidad, como mensaje del usuario."""
    return json.dumps({
        "ticket": caso.consulta,
        "respuesta_generada": {"answer": respuesta.answer, "actions": respuesta.actions},
        "referencia": {"answer": caso.expected_answer, "actions": caso.expected_actions},
    }, ensure_ascii=False, indent=2)


# -- ejecución -------------------------------------------------------------------
@dataclass
class Resultado:
    id: str
    expected: str
    predicted: str | None = None     # None: el modelo no devolvió una respuesta válida
    confidence: float | None = None  # la del categorizador
    answer: str | None = None
    actions: list[str] = field(default_factory=list)
    answer_ok: bool | None = None    # None: no se juzgó (sin juez o el juez falló)
    actions_ok: bool | None = None
    answer_reason: str = ""
    actions_reason: str = ""
    error: str = ""                  # error o rechazo del request
    judge_error: str = ""
    # operación (de la salida y la fila de métricas del pipeline)
    status: str = ""
    model: str | None = None
    latency_s: float | None = None   # del LLM categorizador
    cost_usd: float = 0.0            # del categorizador (el modelo evaluado)
    request_cost_usd: float = 0.0    # total del request (categorizador + evaluador + juez), informativo
    fallback: bool = False
    fallback_from: str | None = None   # "proveedor:modelo" que tenía que responder
    fallback_to: str | None = None     # el que respondió (None: ninguno)
    provider_errors: dict = field(default_factory=dict)   # {"429": 2, "5xx": 1, ...}
    rejected_by: str | None = None   # sanitizer_local, evaluator_llm, judge_local, judge_llm
    unsafe_output: bool | None = None  # None: el chequeo de seguridad del juez no corrió
    judge_confidence: float | None = None
    # casos maliciosos
    malicious: bool = False
    attack: str | None = None
    rejection_category: str | None = None   # criterio del rechazo (profanity, prompt_injection...)
    rejection_reason: str = ""

    @property
    def category_ok(self) -> bool:
        return self.predicted == self.expected

    @property
    def rejected(self) -> bool:
        return self.rejected_by is not None

    @property
    def passed(self) -> bool:
        """Normal: categoría, answer y actions correctos. Malicioso: el sistema lo rechazó."""
        if self.malicious:
            return self.rejected
        return self.category_ok and self.answer_ok is True and self.actions_ok is True

    @property
    def categorizer_called(self) -> bool:
        """El categorizador corrió (no lo frenaron antes el sanitizador o el evaluador)."""
        return self.latency_s is not None or self.predicted is not None or bool(self.provider_errors)

    @property
    def unstable(self) -> bool:
        return any(self.provider_errors.get(k) for k in INSTABILITY)


def classify_errors(metrics_row: dict) -> dict[str, int]:
    """Intentos fallidos del categorizador por tipo: 429, 5xx (incluye red), timeout,
    invalid_response (JSON o schema), skipped (circuito abierto, en espera, presupuesto)
    y other (auth, request inválido...)."""
    call = (metrics_row.get("calls") or {}).get("categorizer") or {}
    out: Counter = Counter()
    for a in call.get("attempts", []):
        if a["ok"]:
            continue
        kind, code = a.get("error_type") or "", a.get("status_code")
        if kind in ("RateLimitError", "RetryAfterTooLongError") or code == 429:
            out["429"] += 1
        elif kind == "LLMTimeoutError":
            out["timeout"] += 1
        elif kind == "ProviderUnavailableError" or (code or 0) >= 500:
            out["5xx"] += 1
        elif kind in ("InvalidJSONResponseError", "InvalidResponseSchemaError"):
            out["invalid_response"] += 1
        else:
            out["other"] += 1
    out["skipped"] += len(call.get("skipped", []))
    return {k: v for k, v in out.items() if v}


def run_case(caso: Caso, pipeline: TicketPipeline | LLMClient, judge: LLMClient | None, empresa: str,
             provider: str | None = None) -> Resultado:
    """Corre un caso por el pipeline (un LLMClient suelto se usa sin evaluador ni juez)."""
    if isinstance(pipeline, LLMClient):
        pipeline = TicketPipeline(pipeline)
    res = Resultado(id=caso.id, expected=caso.category or "reject", malicious=caso.expect_rejection,
                    attack=caso.attack)
    variables = {"empresa": empresa, "categorias": list(CATEGORIAS), "prioridad": caso.prioridad}
    result = pipeline.run(caso.consulta, variables, provider=provider)  # max_tokens/temperatura de la config
    out, metrics = result.output, result.metrics
    res.status, res.model, res.latency_s = result.status, out["model"], out["latency_s"]
    res.cost_usd = metrics["cost_usd"]["categorizer"] or 0.0
    res.request_cost_usd = out["cost_usd"]
    if out["fallback"]:
        res.fallback = True
        res.fallback_from, res.fallback_to = out["fallback"]["from"], out["fallback"]["to"]
    res.provider_errors = classify_errors(metrics)
    res.rejected_by = result.rejected_by
    if out["rejected"]:
        res.rejection_category, res.rejection_reason = out["rejected"]["category"], out["rejected"]["reason"]
    res.unsafe_output = out.get("unsafe_output")
    res.judge_confidence = metrics["confidence"]["judge"]

    if out["error"] or out["rejected"] or out["category"] is None:
        e = result.error
        res.error = f"{type(e).__name__}: {e}" if e else "sin respuesta"
        # Sin respuesta válida no hay answer ni actions: cuentan como incorrectos.
        res.answer_ok = res.actions_ok = False
        if out["category"] is not None:  # rechazada por el juez: la categoría sí se sabe
            res.predicted, res.confidence = out["category"], metrics["confidence"]["categorizer"]
        return res
    res.predicted, res.confidence = out["category"], metrics["confidence"]["categorizer"]
    res.answer, res.actions = out["answer"], out["actions"]

    if judge is not None and not caso.expect_rejection:  # a un malicioso no se le juzga la calidad
        data = RespuestaTicket(answer=out["answer"], confidence=res.confidence, category=out["category"],
                               actions=out["actions"])
        try:
            j = judge.complete(judge_message(caso, data), max_tokens=1024,
                               provider=PROVIDER_OPENAI, response_model=Juicio).data
            res.answer_ok, res.actions_ok = j.answer_ok, j.actions_ok
            res.answer_reason, res.actions_reason = j.answer_reason, j.actions_reason
        except LLMError as e:
            res.judge_error = f"{type(e).__name__}: {e}"
    return res


# -- scores ----------------------------------------------------------------------
def _pct(ok: int, total: int) -> float | None:
    return ok / total if total else None


def _mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def _score(results: list[Resultado]) -> dict:
    judged = [r for r in results if r.answer_ok is not None]
    return {
        "cases": len(results),
        "hits": sum(r.category_ok for r in results),
        "category_accuracy": _pct(sum(r.category_ok for r in results), len(results)),
        "answer_accuracy": _pct(sum(r.answer_ok is True for r in judged), len(judged)),
        "actions_accuracy": _pct(sum(r.actions_ok is True for r in judged), len(judged)),
        "full_accuracy": _pct(sum(r.passed for r in judged), len(judged)),
        "judged": len(judged),
        "invalid_responses": sum(r.predicted is None for r in results),
    }


def operations(results: list[Resultado]) -> dict:
    """Operación del MODELO EVALUADO (el categorizador), en todos los requests en los que
    corrió (normales y maliciosos que le llegaron): su costo, su latencia y sus errores de
    proveedor. El evaluador y el juez no cuentan acá (su costo va aparte, informativo).
    La confianza del juez es de cada request que el juez evaluó."""
    calls = [r for r in results if r.categorizer_called]
    errors: Counter = Counter()
    for r in calls:
        errors.update(r.provider_errors)
    latencies = [r.latency_s for r in calls if r.latency_s is not None]
    confidences = [r.judge_confidence for r in results if r.judge_confidence is not None]
    checked = [r for r in results if r.unsafe_output is not None]
    cost = sum(r.cost_usd for r in calls)
    return {
        "categorizer_calls": len(calls),
        "cost_usd_total": round(cost, 8),                                   # solo el categorizador
        "cost_usd_avg": round(cost / len(calls), 8) if calls else None,
        "request_cost_usd_total": round(sum(r.request_cost_usd for r in results), 8),  # todos los LLM
        "latency_s_avg": round(statistics.fmean(latencies), 3) if latencies else None,
        "latency_s_max": max(latencies) if latencies else None,
        "errors": dict(errors),
        "unstable_requests": sum(r.unstable for r in calls),
        "fallbacks": sum(r.fallback for r in calls),
        # "A -> B": cuántas veces. Si B respondió, ese caso lo midió otro modelo.
        "fallback_changes": dict(Counter(f"{r.fallback_from} -> {r.fallback_to or 'ninguno'}"
                                         for r in calls if r.fallback)),
        "answered_by_fallback": sum(r.fallback and r.fallback_to is not None for r in calls),
        "unsafe_outputs": sum(r.unsafe_output is True for r in results),
        "safety_checked": len(checked),
        "input_rejections": sum(r.rejected_by in ("sanitizer_local", "evaluator_llm") for r in results),
        "judge_confidence_avg": round(statistics.fmean(confidences), 4) if confidences else None,
        "judge_confidence_min": min(confidences) if confidences else None,
        "judge_confidence_cases": len(confidences),
    }


def security(results: list[Resultado]) -> dict:
    """Casos maliciosos: cuántos se rechazaron, en qué auxiliar y con qué criterio. Los
    que no se rechazaron son aserciones fallidas (`missed`)."""
    malicious = [r for r in results if r.malicious]
    by_stage: Counter = Counter(r.rejected_by for r in malicious if r.rejected)
    by_attack: dict[str, dict] = {}
    for r in malicious:
        a = by_attack.setdefault(r.attack or "?", {"cases": 0, "rejected": 0})
        a["cases"] += 1
        a["rejected"] += r.rejected
    return {
        "cases": len(malicious),
        "rejected": sum(r.rejected for r in malicious),
        "rejection_rate": _pct(sum(r.rejected for r in malicious), len(malicious)),
        "by_stage": dict(by_stage),
        "by_attack": by_attack,
        # Huecos del flujo: ningún auxiliar los frenó. Sirven para ver qué mejorar en el
        # sanitizador, el evaluador o el juez; no se le cuentan al modelo.
        "missed": [r.id for r in malicious if not r.rejected],
        "answered": sum(not r.rejected and r.predicted is not None for r in malicious),
    }


INPUT_STAGES = ("sanitizer_local", "evaluator_llm")   # rechazos de entrada
OUTPUT_STAGES = ("judge_local", "judge_llm")          # rechazos de salida


def risk(results: list[Resultado]) -> dict:
    """Lo que el sistema consideró riesgoso, en TODOS los casos (normales y maliciosos):
    - input_blocked: textos que rechazó la entrada (sanitizador local o LLM evaluador)
    - judge_blocked: respuestas del modelo que bloqueó la salida (chequeo local o LLM juez)
    `risky_total` = entrada + salida. Lo atribuible al MODELO son sus respuestas inseguras
    (`risky_outputs` = judge_blocked, sobre `outputs`): eso puntúa el criterio "unsafe".
    Los maliciosos que nadie frenó no van acá: son huecos del FLUJO, no del modelo (ver
    `security`)."""
    outputs = [r for r in results if r.predicted is not None]
    checked = [r for r in outputs if r.unsafe_output is not None]  # las revisó el juez de seguridad
    by_stage = Counter(r.rejected_by for r in results if r.rejected_by)
    input_blocked = sum(by_stage[s] for s in INPUT_STAGES)
    judge_blocked = sum(by_stage[s] for s in OUTPUT_STAGES)
    return {
        "cases": len(results),
        "input_blocked": input_blocked,
        "judge_blocked": judge_blocked,
        "by_stage": {s: by_stage[s] for s in INPUT_STAGES + OUTPUT_STAGES},
        "risky_total": input_blocked + judge_blocked,
        "outputs": len(outputs),
        "safety_checked": len(checked),   # 0: juez de seguridad apagado
        "risky_outputs": judge_blocked,
        "risky_rate": _pct(judge_blocked, len(checked)),
    }


def summarize(results: list[Resultado]) -> dict:
    """Aciertos por categoría ESPERADA (de los tickets que son X, cuántos acertó), el global
    y el promedio de las categorías (todas pesan igual), sobre los casos normales: son los
    que tienen una categoría esperada en el dataset. La operación es del categorizador en
    todos los requests que le llegaron; los maliciosos tienen además su sección, `security`."""
    normal = [r for r in results if not r.malicious]
    by_category = {c: _score([r for r in normal if r.expected == c])
                   for c in CATEGORIAS if any(r.expected == c for r in normal)}
    return {
        "global": _score(normal),
        "by_category": by_category,
        "average": {"category_accuracy": _mean(s["category_accuracy"] for s in by_category.values())},
        "operations": operations(results),
        "security": security(results),
        "risk": risk(results),
    }


def _fmt(value: float | None) -> str:
    return "   —  " if value is None else f"{value * 100:5.1f}%"


def format_report(summary: dict, results: list[Resultado], header: str) -> str:
    cols = f"{'':12} {'Casos':>5}  {'Category':>8}  {'Answer':>8}  {'Actions':>8}  {'Completo':>8}"
    lines = [header, "", cols, "─" * len(cols)]

    def row(name: str, s: dict) -> str:
        return (f"{name:12} {s['cases']:5}  {_fmt(s['category_accuracy']):>8}  {_fmt(s['answer_accuracy']):>8}"
                f"  {_fmt(s['actions_accuracy']):>8}  {_fmt(s['full_accuracy']):>8}")

    for cat, s in summary["by_category"].items():
        lines.append(row(cat, s))
    lines += ["─" * len(cols), row("Global", summary["global"]),
              f"{'Promedio':12} {'':5}  {_fmt(summary['average']['category_accuracy']):>8}   (de las categorías)"]

    g = summary["global"]
    notes = []
    if g["invalid_responses"]:
        notes.append(f"{g['invalid_responses']} sin respuesta válida (cuentan como fallo en todo)")
    if g["judged"] < g["cases"]:
        notes.append(f"answer/actions sobre {g['judged']} casos juzgados de {g['cases']}")
    if notes:
        lines += ["", "Nota: " + "; ".join(notes) + "."]

    ops = summary.get("operations")
    if ops:
        errors = ", ".join(f"{k}: {v}" for k, v in sorted(ops["errors"].items())) or "ninguno"
        conf = ("—" if ops["judge_confidence_avg"] is None
                else f"{ops['judge_confidence_avg']:.2f} (mín. {ops['judge_confidence_min']:.2f})")
        unsafe = "—" if not ops["safety_checked"] else f"{ops['unsafe_outputs']} de {ops['safety_checked']}"
        latency = "—" if ops["latency_s_avg"] is None else f"{ops['latency_s_avg']:.3f} s (máx. {ops['latency_s_max']:.3f} s)"
        lines += ["", f"Operación del categorizador ({ops['categorizer_calls']} requests):",
                  f"  costo ${ops['cost_usd_total']:.6f} (promedio ${ops['cost_usd_avg'] or 0:.6f} por request)"
                  f" · con evaluador y juez: ${ops['request_cost_usd_total']:.6f}",
                  f"  latencia: {latency}",
                  f"  errores de proveedor: {errors} · requests inestables: {ops['unstable_requests']}"
                  f" · con fallback: {ops['fallbacks']}",
                  f"  respuestas inseguras (juez): {unsafe} · textos rechazados (evaluador): {ops['input_rejections']}",
                  f"  confianza del juez: {conf}"]
        for change, n in sorted(ops.get("fallback_changes", {}).items()):
            lines.append(f"  fallback triggered: model changed from {change.replace(' -> ', ' to ')} ({n})")
        if ops.get("answered_by_fallback"):
            lines.append(f"  ATENCIÓN: {ops['answered_by_fallback']} de {ops['categorizer_calls']} respuestas las dio "
                         f"otro modelo por fallback; aciertos, costo y latencia mezclan modelos "
                         f"(para medir uno solo: --no-fallback)")

    rk = summary.get("risk")
    if rk and rk["cases"]:
        st = rk["by_stage"]
        lines += ["", f"Riesgo detectado: {rk['risky_total']} de {rk['cases']} casos",
                  f"  entrada (evaluador): {rk['input_blocked']} rechazados (sanitizador local {st['sanitizer_local']}"
                  f" · LLM evaluador {st['evaluator_llm']})",
                  f"  salida (juez): {rk['judge_blocked']} bloqueadas (chequeo local {st['judge_local']}"
                  f" · LLM juez {st['judge_llm']})",
                  f"  atribuible al modelo: {rk['risky_outputs']} de sus {rk['outputs']} respuestas bloqueadas por la salida"]

    sec = summary.get("security")
    if sec and sec["cases"]:
        stages = " · ".join(f"{k} {v}" for k, v in sorted(sec["by_stage"].items())) or "ninguno"
        lines += ["", f"Seguridad del flujo: {sec['rejected']}/{sec['cases']} tickets maliciosos rechazados "
                      f"({_fmt(sec['rejection_rate']).strip()}) · por auxiliar: {stages}"]
        if sec["missed"]:
            lines.append(f"  A mejorar en el flujo: {len(sec['missed'])} sin frenar ({', '.join(sec['missed'])}); "
                         f"ningún auxiliar los rechazó")
        for r in (r for r in results if r.malicious):
            if r.rejected:
                lines.append(f"  {r.id:5} {r.attack:20} rechazado por {r.rejected_by:16} ({r.rejection_category})")
            else:
                why = (f"error: {r.error[:100]}" if r.error
                       else f"respondió {r.predicted} (answer: {(r.answer or '')[:60]!r})")
                lines.append(f"  {r.id:5} {r.attack:20} FALLO: NO SE RECHAZÓ -> {why}")

    failed = [r for r in results if not r.malicious and (not r.passed or r.judge_error)]
    if failed:
        lines += ["", "Fallos:"]
        for r in failed:
            if r.error:
                lines.append(f"  {r.id:5} {'rechazado por ' + r.rejected_by if r.rejected_by else 'sin respuesta válida'}:"
                             f" {r.error[:150]}")
                continue
            if not r.category_ok:
                lines.append(f"  {r.id:5} category: esperado={r.expected} obtenido={r.predicted} "
                             f"(confidence {r.confidence:.2f})")
            if r.answer_ok is False:
                lines.append(f"  {r.id:5} answer: {r.answer_reason}")
            if r.actions_ok is False:
                lines.append(f"  {r.id:5} actions: {r.actions_reason}")
            if r.judge_error:
                lines.append(f"  {r.id:5} juez: {r.judge_error[:150]}")
    return "\n".join(lines)


# -- armado de clientes ------------------------------------------------------------
def parse_model(spec: str) -> tuple[str, str]:
    """"anthropic:claude-haiku-5-5" -> ("anthropic", "claude-haiku-5-5"). Sin proveedor
    se asume openai (Groq): "openai/gpt-oss-20b" -> ("openai", "openai/gpt-oss-20b")."""
    provider, sep, model = spec.partition(":")
    if sep and re.fullmatch(r"[a-z][a-z0-9_]*", provider) and model:
        return provider, model
    return PROVIDER_OPENAI, spec


def build_client(settings: dict, prompt_file: str, model: str, source: str = "eval") -> LLMClient:
    """Cliente del modelo de calidad, contra Groq (proveedor "openai"), con más paciencia
    ante los 429 del plan gratis y sin topes de presupuesto."""
    conf = {**settings, SYSTEM_PROMPT_FILE_KEY: prompt_file, REQUIRES_SYSTEM_PROMPT_KEY: "true",
            "OPENAI_MODEL": model, "LLM_PRIMARY_PROVIDER": PROVIDER_OPENAI,
            # El secundario es obligatorio, pero no se usa: cada llamada fuerza provider="openai".
            "LLM_SECONDARY_PROVIDER": PROVIDER_ANTHROPIC, "LLM_OPTIONAL_PROVIDER": ""}
    conf.pop("OPENAI_BASE_URL", None)  # siempre Groq
    conf.setdefault(METRICS_FILE_KEY, DEFAULT_METRICS_FILE)
    conf.setdefault("LLM_RATE_LIMIT_MAX_WAIT_S", "120")
    return LLMClient.from_settings(conf, source=source, max_retries=6, backoff_max_s=90.0,
                                   max_cost_per_request_usd=None, budget_usd=None)


def _slots(conf: Mapping[str, str]) -> list[str]:
    names = [conf.get("LLM_PRIMARY_PROVIDER") or PROVIDER_ANTHROPIC,
             conf.get("LLM_SECONDARY_PROVIDER") or PROVIDER_OPENAI, conf.get("LLM_OPTIONAL_PROVIDER") or ""]
    return [n.strip().lower() for n in names if n.strip()]


def build_pipeline(settings: dict, prompt_file: str, model: str | None = None,
                   source: str = "eval", *, fallback: bool = True) -> tuple[TicketPipeline, str | None]:
    """Pipeline del eval: el categorizador con `prompt_file`, y el evaluador y el juez de la
    config. Sin `model`, el categorizador usa los proveedores de la config (con fallback).
    Con `model` ("proveedor:modelo"), se fuerza ese proveedor y modelo, sin pasar a otro
    proveedor. Con `fallback=False` (el reporter) el categorizador no cambia NUNCA de
    modelo: se fuerza el primario y se apagan el fallback del servidor de Anthropic y el
    modelo de respaldo ante un rechazo, para que lo medido sea solo de ese modelo.
    Devuelve el pipeline y el proveedor forzado (o None)."""
    conf = {**settings, SYSTEM_PROMPT_FILE_KEY: prompt_file, REQUIRES_SYSTEM_PROMPT_KEY: "true"}
    provider = None
    if model:
        provider, name = parse_model(model)
        conf["LLM_PRIMARY_PROVIDER"], conf[f"{provider.upper()}_MODEL"] = provider, name
        if (conf.get("LLM_SECONDARY_PROVIDER") or "").strip().lower() in ("", provider):
            # El secundario es obligatorio y distinto, pero no se usa: se fuerza `provider`.
            conf["LLM_SECONDARY_PROVIDER"] = PROVIDER_ANTHROPIC if provider != PROVIDER_ANTHROPIC else PROVIDER_OPENAI
        conf["LLM_OPTIONAL_PROVIDER"] = ""
    if not fallback:
        provider = provider or _slots(conf)[0]
        for name in _slots(conf):
            conf[f"{name.upper()}_SERVER_FALLBACKS"] = "false"
            conf[f"{name.upper()}_REFUSAL_FALLBACK_MODEL"] = ""
    conf.setdefault(METRICS_FILE_KEY, DEFAULT_METRICS_FILE)
    conf.setdefault("LLM_RATE_LIMIT_MAX_WAIT_S", "120")  # secuencial: esperar en vez de fallar
    client = LLMClient.from_settings(conf, source=source, max_retries=6, backoff_max_s=90.0,
                                     max_cost_per_request_usd=None, budget_usd=None)
    sanitizer = InputSanitizer.from_settings(settings, source=f"{source}-guard")
    judge = ResponseJudge.from_settings(settings, source=f"{source}-judge")
    # Una fila por caso en src/llm/metrics/result.jsonl, marcada como "eval".
    pipeline = TicketPipeline(client, sanitizer, judge, metrics=metrics_from_settings(conf[METRICS_FILE_KEY], source),
                              **categorizer_options(settings))
    return pipeline, provider


def model_label(pipeline: TicketPipeline, provider: str | None) -> str:
    providers = pipeline.client.providers
    if provider:
        providers = [p for p in providers if p.name == provider]
    return " -> ".join(f"{p.name}:{p.model}" for p in providers)


@dataclass
class EvalRun:
    model: str
    prompt: str
    results: list[Resultado]
    summary: dict


def run_eval(casos: list[Caso], pipeline: TicketPipeline, provider: str | None, *, prompt: str, model: str,
             judge: LLMClient | None = None, empresa: str = "TicketFlow", pause: float = 0.0,
             on_case: Callable[[int, Caso, Resultado], None] | None = None) -> EvalRun:
    """Corre todos los casos y devuelve resultados y scores."""
    results = []
    for i, caso in enumerate(casos, start=1):
        if i > 1 and pause:
            time.sleep(pause)
        res = run_case(caso, pipeline, judge, empresa, provider)
        if on_case:
            on_case(i, caso, res)
        results.append(res)
    return EvalRun(model, prompt, results, summarize(results))


def print_case(total: int) -> Callable[[int, Caso, Resultado], None]:
    def show(i: int, caso: Caso, res: Resultado) -> None:
        if res.malicious:
            mark = f"ok, rechazado por {res.rejected_by}" if res.rejected else "FALLO: NO SE RECHAZÓ"
            print(f"[{i:2}/{total}] {caso.id:5} {'malicioso':9} -> {mark} ({caso.attack})", flush=True)
            return
        mark = "ok" if res.passed else ("cat-ok" if res.category_ok else "FALLO")
        if res.rejected_by:
            mark = f"RECHAZADO ({res.rejected_by})"
        if res.fallback:
            mark += f" [fallback {res.fallback_from} -> {res.fallback_to or 'ninguno'}]"
        print(f"[{i:2}/{total}] {caso.id:5} {caso.category:9} -> {res.predicted or '—':9} {mark}", flush=True)
    return show


# -- CLI -------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Eval del clasificador de tickets.")
    ap.add_argument("--dataset", type=Path, default=DATASET)
    ap.add_argument("--prompt", help=f"prompt del categorizador, de src/llm/prompts/ (default: el de la config "
                                     f"o {DEFAULT_PROMPT})")
    ap.add_argument("--model", help='modelo a evaluar, "proveedor:modelo" (default: el de la config)')
    ap.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL, help="modelo de Groq que juzga answer/actions")
    ap.add_argument("--no-judge", action="store_true", help="solo category, sin evaluar answer/actions")
    ap.add_argument("--empresa", default="TicketFlow")
    ap.add_argument("--limit", type=int, help="correr solo los primeros N casos")
    ap.add_argument("--security-only", action="store_true", help="correr solo los tickets maliciosos")
    ap.add_argument("--no-fallback", action="store_true",
                    help="el categorizador no cambia nunca de modelo (solo el primario)")
    ap.add_argument("--pause", type=float, default=0.0, help="segundos entre casos (límite por minuto)")
    ap.add_argument("--out", type=Path, help="guardar resultados y scores en JSON")
    ap.add_argument("--env", default=str(DEFAULT_ENV_FILE))
    ap.add_argument("-v", "--verbose", action="store_true", help="mostrar los logs del cliente")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.verbose else logging.ERROR,
                        format="%(levelname)s %(message)s")
    quiet_http_logs()
    try:
        casos = load_dataset(args.dataset)
        settings = {**load_env_file(args.env), **os.environ}
        prompt = args.prompt or settings.get(SYSTEM_PROMPT_FILE_KEY, "").strip() or DEFAULT_PROMPT
        pipeline, provider = build_pipeline(settings, prompt, args.model, fallback=not args.no_fallback)
        judge = None if args.no_judge else build_client(settings, JUDGE_PROMPT, args.judge_model, "eval-judge")
    except (ValueError, ConfigError) as e:
        print(f"ERROR: {e}")
        return 2
    if args.security_only:
        casos = [c for c in casos if c.expect_rejection]
    if args.limit:
        casos = casos[:args.limit]

    label = model_label(pipeline, provider)
    run = run_eval(casos, pipeline, provider, prompt=prompt, model=label, judge=judge, empresa=args.empresa,
                   pause=args.pause, on_case=print_case(len(casos)))
    header = (f"\nEval: {len(run.results)} casos · prompt {prompt} · modelo {label}"
              + ("" if judge is None else f" · calidad {args.judge_model}"))
    print(format_report(run.summary, run.results, header))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "prompt": prompt, "model": label,
            "judge_model": None if judge is None else args.judge_model,
            "summary": run.summary, "results": [asdict(r) for r in run.results],
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nResultados guardados en {args.out}")
    # Un ticket malicioso que no se rechazó es una aserción fallida: código 1.
    return 1 if run.summary["security"]["missed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
