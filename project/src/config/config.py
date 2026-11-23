"""Configuración por variables de entorno (.env) y prompts de sistema (prompts/)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Mapping

from llm.errors import ConfigError

# src/config/.env  (copiar desde src/config/.env.example)
DEFAULT_ENV_FILE = Path(__file__).resolve().parent / ".env"

# project/prompts/<archivo>, elegido con LLM_SYSTEM_PROMPT_FILE
PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"
SYSTEM_PROMPT_FILE_KEY = "LLM_SYSTEM_PROMPT_FILE"
DEFAULT_SYSTEM_PROMPT_FILE = "default.md"
REQUIRES_SYSTEM_PROMPT_KEY = "REQUIRES_SYSTEM_PROMPT"

_TRUE_VALUES = {"1", "true", "yes", "si", "sí", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}

log = logging.getLogger("llm")


def requires_system_prompt(settings: Mapping[str, str]) -> bool:
    """Valor de REQUIRES_SYSTEM_PROMPT (false por defecto). Un valor inválido es un error,
    para que un typo como `ture` no desactive el control sin avisar."""
    raw = settings.get(REQUIRES_SYSTEM_PROMPT_KEY, "").strip().lower()
    if raw in _TRUE_VALUES:
        return True
    if not raw or raw in _FALSE_VALUES:
        return False
    raise ConfigError(f"valor inválido para {REQUIRES_SYSTEM_PROMPT_KEY}={raw!r}")


def load_system_prompt(settings: Mapping[str, str],
                       prompts_dir: str | Path | None = None) -> str | None:
    """Devuelve el prompt de sistema de prompts/, o None si no hay uno y no es obligatorio.

    Con REQUIRES_SYSTEM_PROMPT=true, un prompt inexistente o vacío lanza ConfigError.
    """
    required = requires_system_prompt(settings)
    configured = settings.get(SYSTEM_PROMPT_FILE_KEY, "").strip()
    name = configured or DEFAULT_SYSTEM_PROMPT_FILE
    base = Path(PROMPTS_DIR if prompts_dir is None else prompts_dir).resolve()
    path = (base / name).resolve()
    if not path.is_relative_to(base):
        raise ConfigError(f"{SYSTEM_PROMPT_FILE_KEY}={name!r} está fuera de la carpeta prompts")
    if not path.is_file():
        if required:
            raise ConfigError(f"{REQUIRES_SYSTEM_PROMPT_KEY}=true y no existe el prompt {name!r} en {base}")
        if configured:  # pidieron un archivo puntual: probablemente sea un error de nombre
            log.warning("no existe el prompt %r en %s: se continúa sin system", name, base)
        return None
    try:
        text = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError) as e:
        raise ConfigError(f"no se pudo leer el prompt {name!r}: {e}") from e
    if not text:
        if required:
            raise ConfigError(f"{REQUIRES_SYSTEM_PROMPT_KEY}=true y el prompt {name!r} está vacío")
        return None
    return text


def load_env_file(path: str | Path) -> dict[str, str]:
    """Parser mínimo de .env: líneas CLAVE=valor, ignora comentarios y vacías,
    acepta `export ` y comillas. Si el archivo no existe devuelve {}."""
    values: dict[str, str] = {}
    p = Path(path)
    if not p.is_file():
        return values
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.removeprefix("export ").partition("=")
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        else:
            val = val.split(" #", 1)[0].strip()  # comentario al final de la línea
        values[key.strip()] = val
    return values