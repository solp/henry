"""Eval del clasificador de tickets contra un dataset etiquetado.

Por cada caso de dataset.jsonl llama al modelo real (igual que la CLI) y mide:
  - category: accuracy contra la categoría etiquetada
  - answer y actions: un segundo modelo (juez) decide si son correctas, usando la
    referencia escrita en el dataset

Imprime el score global y por categoría. Uso, desde project/:

    python3 evals/runner.py                       # Groq, openai/gpt-oss-20b (plan gratis)
    python3 evals/runner.py --limit 5             # prueba rápida
    python3 evals/runner.py --prompt system_v3.py --out evals/results/v3.json
    python3 evals/runner.py --no-judge            # solo category, sin juez

Necesita una API key de Groq en OPENAI_API_KEY o GROQ_API_KEY (src/config/.env).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pydantic import BaseModel, ConfigDict, Field, ValidationError  # noqa: E402

from config.config import DEFAULT_ENV_FILE, load_env_file  # noqa: E402
from llm.client import LLMClient  # noqa: E402
from llm.errors import InvalidJSONResponseError, LLMError  # noqa: E402
from llm.metrics import DEFAULT_METRICS_FILE, METRICS_FILE_KEY, metrics_from_settings  # noqa: E402
from llm.provider import PROVIDER_ANTHROPIC, PROVIDER_OPENAI  # noqa: E402
from llm.schemas import CATEGORIAS, Categoria, RespuestaTicket, Texto  # noqa: E402

DATASET = Path(__file__).resolve().parent / "dataset.jsonl"
DEFAULT_PROMPT = "system_v4.py"
JUDGE_PROMPT = "eval_judge_v1.py"
# Modelos de Groq, gratis dentro de los límites del plan free. El juez es otro modelo,
# más grande, para que no se califique a sí mismo.
DEFAULT_MODEL = "openai/gpt-oss-20b"
DEFAULT_JUDGE_MODEL = "openai/gpt-oss-120b"
MIN_CASES = 30


# -- dataset ---------------------------------------------------------------------
class Caso(BaseModel):
    """Una línea de dataset.jsonl."""
    model_config = ConfigDict(extra="forbid", strict=True)

    id: Texto
    consulta: Texto
    prioridad: str = "media"
    category: Categoria
    expected_answer: Texto
    expected_actions: list[Texto] = Field(min_length=1)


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
    if len(casos) < min_cases:
        errores.append(f"tiene {len(casos)} casos y se necesitan al menos {min_cases}")
    faltan = set(CATEGORIAS) - {c.category for c in casos}
    if faltan:
        errores.append(f"no hay casos de: {', '.join(sorted(faltan))}")
    if errores:
        raise ValueError(f"dataset inválido ({path}):\n  " + "\n  ".join(errores))
    return casos


# -- juez ------------------------------------------------------------------------
class Juicio(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    answer_ok: bool
    answer_reason: str
    actions_ok: bool
    actions_reason: str


def judge_message(caso: Caso, respuesta: RespuestaTicket) -> str:
    """Lo que ve el juez, como mensaje del usuario."""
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
    confidence: float | None = None
    answer: str | None = None
    actions: list[str] = field(default_factory=list)
    answer_ok: bool | None = None    # None: no se juzgó (sin juez o el juez falló)
    actions_ok: bool | None = None
    answer_reason: str = ""
    actions_reason: str = ""
    error: str = ""                  # error del modelo evaluado
    judge_error: str = ""
    latency_ms: float = 0.0

    @property
    def category_ok(self) -> bool:
        return self.predicted == self.expected

    @property
    def passed(self) -> bool:
        """El caso completo: categoría, answer y actions correctos."""
        return self.category_ok and self.answer_ok is True and self.actions_ok is True


def run_case(caso: Caso, client: LLMClient, judge: LLMClient | None, empresa: str) -> Resultado:
    res = Resultado(id=caso.id, expected=caso.category)
    variables = {"empresa": empresa, "categorias": list(CATEGORIAS), "prioridad": caso.prioridad}
    try:
        r = client.complete(caso.consulta, variables=variables, max_tokens=1024,
                            provider=PROVIDER_OPENAI, response_model=RespuestaTicket)
    except LLMError as e:
        res.error = f"{type(e).__name__}: {e}"
        # Sin respuesta válida no hay answer ni actions: cuentan como incorrectos.
        res.answer_ok = res.actions_ok = False
        return res
    data: RespuestaTicket = r.data
    res.predicted, res.confidence = data.category, data.confidence
    res.answer, res.actions, res.latency_ms = data.answer, data.actions, r.latency_ms

    if judge is not None:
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


def _score(results: list[Resultado]) -> dict:
    judged = [r for r in results if r.answer_ok is not None]
    return {
        "cases": len(results),
        "category_accuracy": _pct(sum(r.category_ok for r in results), len(results)),
        "answer_accuracy": _pct(sum(r.answer_ok is True for r in judged), len(judged)),
        "actions_accuracy": _pct(sum(r.actions_ok is True for r in judged), len(judged)),
        "full_accuracy": _pct(sum(r.passed for r in judged), len(judged)),
        "judged": len(judged),
        "invalid_responses": sum(r.predicted is None for r in results),
    }


def summarize(results: list[Resultado]) -> dict:
    """Score global y por categoría ESPERADA (de los tickets que son X, cuántos acertó)."""
    return {
        "global": _score(results),
        "by_category": {c: _score([r for r in results if r.expected == c])
                        for c in CATEGORIAS if any(r.expected == c for r in results)},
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
    lines += ["─" * len(cols), row("Global", summary["global"])]

    g = summary["global"]
    notes = []
    if g["invalid_responses"]:
        notes.append(f"{g['invalid_responses']} respuestas inválidas (cuentan como fallo en todo)")
    if g["judged"] < g["cases"]:
        notes.append(f"answer/actions sobre {g['judged']} casos juzgados de {g['cases']}")
    if notes:
        lines += ["", "Nota: " + "; ".join(notes) + "."]

    failed = [r for r in results if not r.passed or r.judge_error]
    if failed:
        lines += ["", "Fallos:"]
        for r in failed:
            if r.error:
                lines.append(f"  {r.id:5} sin respuesta válida: {r.error[:150]}")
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


# -- CLI -------------------------------------------------------------------------
def build_client(settings: dict, prompt_file: str, model: str, source: str = "eval") -> LLMClient:
    """Cliente contra Groq (proveedor "openai"), con más paciencia ante los 429 del plan
    gratis y sin topes de presupuesto (los precios cargados son de lista, no se cobran)."""
    conf = {**settings, "LLM_SYSTEM_PROMPT_FILE": prompt_file, "REQUIRES_SYSTEM_PROMPT": "true",
            "OPENAI_MODEL": model, "LLM_PRIMARY_PROVIDER": PROVIDER_OPENAI,
            # El secundario es obligatorio, pero no se usa: cada llamada fuerza provider="openai".
            "LLM_SECONDARY_PROVIDER": PROVIDER_ANTHROPIC, "LLM_OPTIONAL_PROVIDER": ""}
    conf.pop("OPENAI_BASE_URL", None)  # siempre Groq
    # Cada llamada queda en data/metrics.jsonl, marcada como "eval" o "eval-judge".
    metrics = metrics_from_settings(settings.get(METRICS_FILE_KEY, DEFAULT_METRICS_FILE), source=source)
    return LLMClient.from_settings(conf, max_retries=6, backoff_max_s=90.0,
                                   max_cost_per_request_usd=None, budget_usd=None, metrics=metrics)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Eval del clasificador de tickets.")
    ap.add_argument("--dataset", type=Path, default=DATASET)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT, help="template de src/llm/prompts/")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="modelo de Groq a evaluar")
    ap.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL, help="modelo de Groq que juzga")
    ap.add_argument("--no-judge", action="store_true", help="solo category, sin evaluar answer/actions")
    ap.add_argument("--empresa", default="TicketFlow")
    ap.add_argument("--limit", type=int, help="correr solo los primeros N casos")
    ap.add_argument("--pause", type=float, default=0.0, help="segundos entre casos (límite por minuto)")
    ap.add_argument("--out", type=Path, help="guardar resultados y scores en JSON")
    ap.add_argument("--env", default=str(DEFAULT_ENV_FILE))
    ap.add_argument("-v", "--verbose", action="store_true", help="mostrar los logs del cliente")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.verbose else logging.ERROR,
                        format="%(levelname)s %(message)s")
    try:
        casos = load_dataset(args.dataset)
        settings = {**load_env_file(args.env), **os.environ}
        client = build_client(settings, args.prompt, args.model)
        judge = None if args.no_judge else build_client(settings, JUDGE_PROMPT, args.judge_model, "eval-judge")
    except (ValueError, LLMError) as e:
        print(f"ERROR: {e}")
        return 2
    if args.limit:
        casos = casos[:args.limit]

    results = []
    for i, caso in enumerate(casos, start=1):
        if i > 1 and args.pause:
            time.sleep(args.pause)
        res = run_case(caso, client, judge, args.empresa)
        mark = "ok" if res.passed else ("cat-ok" if res.category_ok else "FALLO")
        print(f"[{i:2}/{len(casos)}] {caso.id:5} {caso.category:9} -> {res.predicted or '—':9} {mark}",
              flush=True)
        results.append(res)

    summary = summarize(results)
    spent = client.spent_usd + (judge.spent_usd if judge else 0.0)
    header = (f"\nEval: {len(results)} casos · prompt {args.prompt} · modelo {args.model}"
              + ("" if judge is None else f" · juez {args.judge_model}")
              + f"\nCosto a precio de lista: ${spent:.4f} (en el plan gratis de Groq no se cobra)")
    print(format_report(summary, results, header))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "prompt": args.prompt, "model": args.model,
            "judge_model": None if judge is None else args.judge_model,
            "summary": summary, "results": [asdict(r) for r in results],
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nResultados guardados en {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
