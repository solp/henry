"""CLI del conector LLM.

    python project/src/main.py "tu pregunta" --var prioridad=alta [--provider openai] [--env-file ruta/.env]

Por stdout sale siempre un JSON (ver TicketPipeline): la respuesta (answer, confidence,
category, actions) más el modelo, la latencia del LLM, el costo total del request, si hubo
fallback, si la respuesta era insegura (con LLM_JUDGE_SAFETY=on), y el error o el rechazo
con quién lo generó. Con el juez prendido, `confidence` es la del juez. Todo lo demás
(resumen, confianza del categorizador y del juez) va a los logs de consola (stderr).
"""

from __future__ import annotations

import argparse
import json
import logging
import os

from config.config import DEFAULT_ENV_FILE, load_env_file, quiet_http_logs
from llm.client.client import DEFAULT_MAX_TOKENS, LLMClient  # noqa: F401  (los tests lo reemplazan)
from llm.client.errors import (AllProvidersFailedError, ConfigError, InvalidJSONResponseError, LLMError,
                               UnsafeOutputError)
from llm.guardrails.judge import ResponseJudge  # noqa: F401  (los tests lo reemplazan)
from llm.guardrails.sanitizer import InputSanitizer  # noqa: F401  (los tests lo reemplazan)
from llm.guardrails.role_settings import switch
from llm.guardrails.schemas import CATEGORIAS
from llm.metrics import DEFAULT_METRICS_FILE, METRICS_FILE_KEY
from llm.pipeline import STATUS_ERROR, STATUS_REJECTED, STATUS_REVIEW, TicketPipeline, error_output

# Códigos de salida
EXIT_OK = 0
EXIT_LLM_ERROR = 1          # proveedores caídos, 429, timeouts, circuito abierto, etc.
EXIT_CONFIG_ERROR = 2       # configuración inválida: no se llamó a ningún proveedor
EXIT_INVALID_RESPONSE = 3   # todos los modelos respondieron, pero ninguno con JSON válido
                            # que cumpla RespuestaTicket
EXIT_UNSAFE_INPUT = 4       # el texto del usuario se rechazó por seguridad (lista negra o guard)
EXIT_NEEDS_REVIEW = 5       # el juez tiene baja confianza en la respuesta: revisión humana
EXIT_UNSAFE_OUTPUT = 6      # la respuesta se bloqueó por seguridad: no se muestra

DEFAULT_EMPRESA = "EMPRESA_SOL"  # se puede cambiar con --var empresa=...

log = logging.getLogger("llm.cli")

CHECK_CREDENTIALS_KEY = "LLM_CHECK_CREDENTIALS"   # on (default): verificar keys y modelos al arrancar


def emit(output: dict) -> None:
    """Lo único que sale por stdout: la salida del request, en JSON."""
    print(json.dumps(output, indent=2, ensure_ascii=False))

def exit_code(e: LLMError) -> int:
    """3 si TODOS los proveedores fallaron por JSON inválido o fuera del schema; si no, 1."""
    errors = e.errors if isinstance(e, AllProvidersFailedError) else [e] ## AllProvidersFailedError es un error contenedor de otros errores
    if errors and all(isinstance(x, InvalidJSONResponseError) for x in errors):
        return EXIT_INVALID_RESPONSE  # InvalidResponseSchemaError también es InvalidJSONResponseError
    return EXIT_LLM_ERROR

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Consulta un LLM vía el conector multi-proveedor.")
    ap.add_argument("prompt")
    ap.add_argument("--provider", help="forzar un proveedor (sin fallback)")
    ap.add_argument("--var", action="append", default=[], metavar="CLAVE=VALOR",
                    help="variable del template de sistema (se puede enviar --var por cada variable)") ## python3 src/main.py "no recibo mi dinero" --var empresa=ACME --var prioridad=alta
    ap.add_argument("--max-tokens", type=int, default=None,
                    help=f"tokens máximos del categorizador (default: LLM_MAX_TOKENS o {DEFAULT_MAX_TOKENS})")
    ap.add_argument("--stream", action="store_true", help="mostrar la respuesta a medida que llega")
    ap.add_argument("--env-file", default=str(DEFAULT_ENV_FILE), help="archivo .env a leer")
    args = ap.parse_args(argv)

    variables = {"empresa": DEFAULT_EMPRESA}

    for item in args.var:
        key, separator, value = item.partition("=")
        if not separator or not key.strip():
            ap.error(f"--var debe tener el formato CLAVE=VALOR: {item!r}")
        variables[key.strip()] = value

    # La prioridad no tiene valor por defecto: la tiene que enviar el cliente.
    if not variables.get("prioridad", "").strip():
        ap.error("falta la prioridad: enviarla con --var prioridad=VALOR")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    quiet_http_logs()

    # Configuración: el .env como base; las variables exportadas en la shell lo pisan.
    settings = {**load_env_file(args.env_file), **os.environ}

    # Cada ejecución deja una línea en src/llm/metrics/result.jsonl (LLM_METRICS_FILE=off lo desactiva).
    settings.setdefault(METRICS_FILE_KEY, DEFAULT_METRICS_FILE)

    try:
        # Categorizador, evaluador del texto del usuario (LLM_INPUT_GUARD) y juez de la
        # respuesta (LLM_OUTPUT_JUDGE / LLM_JUDGE_SAFETY).
        pipeline = TicketPipeline.from_settings(settings, source="cli")
        if pipeline.judge.active and args.stream:
            # En streaming el texto se muestra mientras llega: el juez no podría frenarlo.
            raise ConfigError("--stream no se puede usar con el juez prendido "
                              "(LLM_OUTPUT_JUDGE=on o LLM_JUDGE_SAFETY=on)")
    except ConfigError as e:
        log.error("configuration error: %s", e)
        emit(error_output(e))
        return EXIT_CONFIG_ERROR

    # Un log por modelo: si el proveedor acepta su API key y conoce el modelo (sin gastar
    # tokens). Solo informa: un modelo rechazado no corta el request (puede haber fallback).
    try:
        if switch(settings, CHECK_CREDENTIALS_KEY, default=True):
            pipeline.check_credentials()
    except ConfigError as e:
        log.error("configuration error: %s", e)
        emit(error_output(e))
        return EXIT_CONFIG_ERROR

    # Las categorías no vienen de la consola: salen de RespuestaTicket, y la respuesta
    # se valida contra esa clase.
    variables["categorias"] = list(CATEGORIAS)

    on_text = (lambda text: print(text, end="", flush=True)) if args.stream else None
    result = pipeline.run(args.prompt, variables, max_tokens=args.max_tokens, provider=args.provider,
                          on_text=on_text)
    if args.stream:
        print()
    out = result.output

    log.info("result:\n%s", json.dumps(pipeline.summary(), indent=2, ensure_ascii=False))
    if out["model"]:
        log.info("--- provider: %s / model: %s (%.3f s, request_total $%.6f) ---", result.metrics["provider"], out["model"],
                 out["latency_s"], out["cost_usd"])
    if out["fallback"]:
        log.warning("%s", out["fallback"]["message"])
    confidence = result.metrics["confidence"]
    if confidence["categorizer"] is not None:
        if result.juicio is None:
            log.info("confidence: categorizer %.2f (judge off)", confidence["categorizer"])
        else:
            log.info("confidence: categorizer %.2f, judge %.2f",
                     confidence["categorizer"], confidence["judge"])
            log.info("confidence: judge %s", json.dumps(result.juicio.model_dump(), ensure_ascii=False))

    if args.stream:   # el texto ya salió por stdout; el resto va a los logs
        log.info("output: %s", json.dumps(out, ensure_ascii=False))
    else:
        emit(out)

    if result.status == STATUS_REJECTED:
        rejected = out["rejected"]
        side = "BLOCKED" if isinstance(result.error, UnsafeOutputError) else "REJECTED"
        log.warning("%s by %s: %s", side, rejected["by"], rejected["reason"])
        return EXIT_UNSAFE_OUTPUT if isinstance(result.error, UnsafeOutputError) else EXIT_UNSAFE_INPUT
    if result.status == STATUS_ERROR:
        log.error("LLM error %s: %s", out["error"]["llm"], result.error)
        return exit_code(result.error)
    if result.status == STATUS_REVIEW:
        log.warning("MANUAL REVIEW: judge confidence %.2f (minimum %.2f), category %s",
                    result.juicio.confidence, pipeline.judge.min_confidence,
                    "ok" if result.juicio.category_ok else "wrong")
        return EXIT_NEEDS_REVIEW
    return EXIT_OK

if __name__ == "__main__":
    raise SystemExit(main())
