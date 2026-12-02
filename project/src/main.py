"""CLI del conector LLM.

    python project/src/main.py "tu pregunta" [--provider openai] [--env-file ruta/.env]
"""

from __future__ import annotations

import argparse
import json
import logging
import os

from config.config import DEFAULT_ENV_FILE, load_env_file
from llm.errors import AllProvidersFailedError, ConfigError, InvalidJSONResponseError, LLMError
from llm.client import LLMClient
from llm.client import DEFAULT_MAX_TOKENS
from llm.metrics import DEFAULT_METRICS_FILE, METRICS_FILE_KEY
from llm.schemas import CATEGORIAS, RespuestaTicket

# Códigos de salida
EXIT_OK = 0
EXIT_LLM_ERROR = 1          # proveedores caídos, 429, timeouts, circuito abierto, etc.
EXIT_CONFIG_ERROR = 2       # configuración inválida: no se llamó a ningún proveedor
EXIT_INVALID_RESPONSE = 3   # todos los modelos respondieron, pero ninguno con JSON válido
                            # que cumpla RespuestaTicket

DEFAULT_EMPRESA = "EMPRESA_SOL"  # se puede cambiar con --var empresa=...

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
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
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

    # Configuración: el .env como base; las variables exportadas en la shell lo pisan.
    settings = {**load_env_file(args.env_file), **os.environ}

    # Cada ejecución deja una línea en data/metrics.jsonl (LLM_METRICS_FILE=off lo desactiva).
    settings.setdefault(METRICS_FILE_KEY, DEFAULT_METRICS_FILE)

    try:
        client = LLMClient.from_settings(settings, source="cli")
    except ConfigError as e:
        print(f"ERROR de configuración: {e}")
        return EXIT_CONFIG_ERROR

    # Las categorías no vienen de la consola: salen de RespuestaTicket, y la respuesta
    # se valida contra esa clase.
    variables["categorias"] = list(CATEGORIAS)

    try:
        if args.stream:
            stream = client.stream(args.prompt, variables=variables, max_tokens=args.max_tokens,
                                   provider=args.provider)
            for texto in stream:
                print(texto, end="", flush=True)
            print()
            r = stream.response
        else:
            r = client.complete(args.prompt, variables=variables, max_tokens=args.max_tokens,
                                provider=args.provider, response_model=RespuestaTicket)
    except LLMError as e:
        print(f"ERROR: {e}")
        return exit_code(e)
    finally:
        print(json.dumps(client.summary(), indent=2, ensure_ascii=False))
    header = f"--- {r.provider} / {r.model} ({r.latency_ms:.0f} ms, ${r.cost_usd:.6f}) ---"
    print(f"\n{header}" if args.stream else f"\n{header}\n{r.text}")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
