"""Configuración por variables de entorno (.env) y templates de sistema (llm/prompts/)."""

from __future__ import annotations

import ast
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from llm.client.errors import ConfigError

# src/config/.env  (copiar desde src/config/.env.example)
DEFAULT_ENV_FILE = Path(__file__).resolve().parent / ".env"

# src/llm/prompts/<archivo versionado>, elegido con LLM_SYSTEM_PROMPT_FILE
PROMPTS_DIR = Path(__file__).resolve().parents[1] / "llm" / "prompts"
TEMPLATE_VARIABLE = "TEMPLATE"  # nombre de la constante en los prompts .py
SYSTEM_PROMPT_FILE_KEY = "LLM_SYSTEM_PROMPT_FILE"
DEFAULT_SYSTEM_PROMPT_FILE = "default.md"
REQUIRES_SYSTEM_PROMPT_KEY = "REQUIRES_SYSTEM_PROMPT"

_TRUE_VALUES = {"1", "true", "yes", "si", "sí", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}

log = logging.getLogger("llm")

# Clientes HTTP de los SDKs: en INFO loguean cada request ("HTTP Request: POST ...").
HTTP_LOGGERS = ("httpx", "httpx2", "httpcore")


def quiet_http_logs() -> None:
    """Solo deja pasar WARNING o más de los clientes HTTP de los SDKs."""
    for name in HTTP_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def requires_system_prompt(settings: Mapping[str, str]) -> bool:
    """Valor de REQUIRES_SYSTEM_PROMPT (false por defecto). Un valor inválido es un error,
    para que un typo como `ture` no desactive el control sin avisar."""
    raw = settings.get(REQUIRES_SYSTEM_PROMPT_KEY, "").strip().lower()
    if raw in _TRUE_VALUES:
        return True
    if not raw or raw in _FALSE_VALUES:
        return False
    raise ConfigError(f"valor inválido para {REQUIRES_SYSTEM_PROMPT_KEY}={raw!r}")


def _read_template(path: Path) -> str:
    """Lee un .txt/.md tal cual. De un .py toma `TEMPLATE` sin ejecutar el archivo."""
    source = path.read_text(encoding="utf-8")
    if path.suffix != ".py":
        return source.strip()
    template = None
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign):
            target, value = node.target, node.value
        else:
            continue
        if isinstance(target, ast.Name) and target.id == TEMPLATE_VARIABLE:
            template = value
    if not (isinstance(template, ast.Constant) and isinstance(template.value, str)):
        raise ConfigError(f"{path.name} debe definir {TEMPLATE_VARIABLE} como un texto fijo")
    return template.value.strip()


def _find_in_subfolders(base: Path, name: str) -> Path | None:
    """Un nombre sin carpeta ("categorizer_v5.yaml") se busca también en las subcarpetas de
    prompts/ (categorizer/, evaluator/...). Si está en más de una, hay que indicar la carpeta."""
    if Path(name).name != name:  # ya trae carpeta: "evaluator/guard_v1.py"
        return None
    found = sorted(p for p in base.rglob(name) if p.is_file() and "__pycache__" not in p.parts)
    if len(found) > 1:
        options = ", ".join(str(p.relative_to(base)) for p in found)
        raise ConfigError(f"el prompt {name!r} está en más de una carpeta ({options}): "
                          f"indicá cuál en {SYSTEM_PROMPT_FILE_KEY}")
    return found[0] if found else None


# -- prompts .yaml -------------------------------------------------------------------
YAML_SUFFIXES = (".yaml", ".yml")
_YAML_KEYS = {"version", "technique", "description", "notes", "system", "user", "user_input"}
_USER_INPUT_KEYS = {"escape", "datamark"}
TICKET_VARIABLE = "ticket"       # en el template `user`: el texto del usuario
BOUNDARY_VARIABLE = "boundary"   # delimitador aleatorio, distinto en cada request


@dataclass(frozen=True)
class PromptFile:
    """Un prompt versionado. `system`: template de sistema. `user`: template del mensaje
    del usuario, con {ticket} (None: el ticket se manda tal cual). `escape`: escapar < > &
    del ticket antes de insertarlo. `datamark`: reemplazar los espacios del ticket por este
    caracter, para marcar que todo ese texto es dato (spotlighting)."""
    system: str
    user: str | None = None
    escape: bool = False
    datamark: str | None = None
    version: str | None = None


def _read_yaml(path: Path) -> PromptFile:
    """Lee un prompt .yaml:

        version: v4
        technique: few-shot + zero-shot
        system: |
          ...{empresa}...{categorias}...{prioridad}...
        user: |                 # opcional
          <ticket>{ticket}</ticket>
        user_input:             # opcional
          escape: true
          datamark: "^"
    """
    try:
        import yaml
    except ImportError as e:  # pragma: no cover - depende del entorno
        raise ValueError("para los prompts .yaml hace falta PyYAML: pip install -r requirements.txt") from e
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ValueError(f"YAML inválido: {e}") from e
    if not isinstance(data, dict):
        raise ValueError("tiene que ser un mapa con al menos la clave `system`")
    unknown = sorted(set(data) - _YAML_KEYS)
    if unknown:
        raise ValueError(f"claves desconocidas: {', '.join(unknown)} (válidas: {', '.join(sorted(_YAML_KEYS))})")
    system, user = data.get("system"), data.get("user")
    if not isinstance(system, str) or not system.strip():
        raise ValueError("`system` tiene que ser un texto no vacío")
    if user is not None and (not isinstance(user, str) or "{" + TICKET_VARIABLE + "}" not in user):
        raise ValueError("`user` tiene que ser un texto que incluya {ticket}")
    user_input = data.get("user_input") or {}
    if not isinstance(user_input, dict) or set(user_input) - _USER_INPUT_KEYS:
        raise ValueError(f"`user_input` solo admite: {', '.join(sorted(_USER_INPUT_KEYS))}")
    escape, datamark = user_input.get("escape", False), user_input.get("datamark")
    if not isinstance(escape, bool):
        raise ValueError("`user_input.escape` tiene que ser true o false")
    if datamark is not None and (not isinstance(datamark, str) or not datamark.strip() or len(datamark) > 3):
        raise ValueError("`user_input.datamark` tiene que ser un caracter (o hasta 3), sin espacios")
    version = data.get("version")
    return PromptFile(system.strip(), user.strip() if user else None, escape, datamark,
                      None if version is None else str(version))


def load_system_prompt(settings: Mapping[str, str],
                       prompts_dir: str | Path | None = None) -> str | None:
    """Devuelve el template de sistema de llm/prompts/, o None si no hay uno y no es obligatorio.

    Con REQUIRES_SYSTEM_PROMPT=true, un prompt inexistente o vacío lanza ConfigError.
    """
    prompt = load_prompt(settings, prompts_dir)
    return None if prompt is None else prompt.system


def load_prompt(settings: Mapping[str, str], prompts_dir: str | Path | None = None) -> PromptFile | None:
    """Como load_system_prompt, pero devuelve el prompt completo: de un .yaml, también el
    template del usuario y cómo insertar el ticket. Los .py/.md/.txt solo tienen system."""
    required = requires_system_prompt(settings)
    configured = settings.get(SYSTEM_PROMPT_FILE_KEY, "").strip()
    name = configured or DEFAULT_SYSTEM_PROMPT_FILE
    base = Path(PROMPTS_DIR if prompts_dir is None else prompts_dir).resolve()
    path = (base / name).resolve()

    if not path.is_relative_to(base):
        raise ConfigError(f"{SYSTEM_PROMPT_FILE_KEY}={name!r} está fuera de la carpeta prompts")
    if not path.is_file():
        path = _find_in_subfolders(base, name) or path
    if not path.is_file():
        if required:
            raise ConfigError(f"{REQUIRES_SYSTEM_PROMPT_KEY}=true y no existe el prompt {name!r} en {base}")
        if configured:  # pidieron un archivo puntual: probablemente sea un error de nombre
            log.warning("prompt %r not found in %s: continuing without a system prompt", name, base)
        return None
    
    try:
        prompt = _read_yaml(path) if path.suffix in YAML_SUFFIXES else PromptFile(_read_template(path))
    except (OSError, SyntaxError, ValueError) as e:  # ValueError incluye errores de encoding
        raise ConfigError(f"no se pudo leer el prompt {name!r}: {e}") from e
    if not prompt.system:
        if required:
            raise ConfigError(f"{REQUIRES_SYSTEM_PROMPT_KEY}=true y el prompt {name!r} está vacío")
        return None
    return prompt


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
            # Comentario al final de la línea: un # al principio del valor o después de un
            # espacio. "KEY=   # texto" queda vacío; "KEY=a#b" conserva el #.
            val = re.split(r"(?:^|\s)#", val, maxsplit=1)[0].strip()
        values[key.strip()] = val
    return values