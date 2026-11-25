"""CLI del conector LLM.

    python project/src/main.py "tu pregunta" [--provider openai] [--env ruta/.env]
"""

from __future__ import annotations

import argparse
import json
import logging
import os

from config.config import DEFAULT_ENV_FILE, load_env_file
from llm.errors import ConfigError, LLMError
from llm.client import LLMClient
from llm.schemas import CATEGORIAS, ClasificacionTicket


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Consulta un LLM vía el conector multi-proveedor.")
    ap.add_argument("prompt")
    ap.add_argument("--provider", help="forzar un proveedor (sin fallback)")
    ap.add_argument("--var", action="append", default=[], metavar="CLAVE=VALOR",
                    help="variable del template de sistema (se puede repetir)")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--stream", action="store_true", help="mostrar la respuesta a medida que llega")
    ap.add_argument("--env", default=str(DEFAULT_ENV_FILE), help="archivo .env a leer")
    args = ap.parse_args(argv)
    variables = {}
    for item in args.var:
        key, separator, value = item.partition("=")
        if not separator or not key.strip():
            ap.error(f"--var debe tener el formato CLAVE=VALOR: {item!r}")
        variables[key.strip()] = value

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    # Configuración: el .env como base; las variables exportadas en la shell lo pisan.
    settings = {**load_env_file(args.env), **os.environ}
    try:
        client = LLMClient.from_settings(settings)
    except ConfigError as e:
        print(f"ERROR de configuración: {e}")
        return 2

    # Las categorías no vienen de la consola: salen de ClasificacionTicket, y la respuesta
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
                                provider=args.provider, response_model=ClasificacionTicket)
    except LLMError as e:
        print(f"ERROR: {e}")
        return 1
    finally:
        print(json.dumps(client.summary(), indent=2, ensure_ascii=False))
    header = f"--- {r.provider} / {r.model} ({r.latency_ms:.0f} ms, ${r.cost_usd:.6f}) ---"
    print(f"\n{header}" if args.stream else f"\n{header}\n{r.text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
