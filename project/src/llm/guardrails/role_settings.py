"""Configuración de los LLM auxiliares (guard de entrada y juez de salida).

Cada uno es un LLMClient aparte, con proveedores, modelos y API keys propios que se
configuran a mano con un prefijo (LLM_GUARD_*, LLM_JUDGE_*). No se toma nada del
categorizador salvo la conexión de cada proveedor (TYPE y BASE_URL):

    <PREFIJO>PRIMARY_PROVIDER=openai           obligatoria
    <PREFIJO>SECONDARY_PROVIDER=anthropic      obligatoria
    <PREFIJO>OPTIONAL_PROVIDER=                opcional (vacía/off: sin opcional)
    <PREFIJO>OPENAI_MODEL=openai/gpt-oss-20b   obligatorias para cada proveedor usado
    <PREFIJO>OPENAI_API_KEY=...
    <PREFIJO><PROVEEDOR>_PRICE_INPUT / _PRICE_OUTPUT / _TIMEOUT_S / _EFFORT   opcionales
    <PREFIJO>ANTHROPIC_REFUSAL_FALLBACK_MODEL                                 opcional
"""

from __future__ import annotations

import re
from typing import Callable, Mapping

from ..client.errors import ConfigError

PROVIDER_SLOTS = ("PRIMARY_PROVIDER", "SECONDARY_PROVIDER", "OPTIONAL_PROVIDER")
PROVIDER_OPTION = re.compile(
    r"[A-Z][A-Z0-9]*_(?:MODEL|API_KEY|PRICE_INPUT|PRICE_OUTPUT|TIMEOUT_S|EFFORT|REFUSAL_FALLBACK_MODEL)")
ENABLED = {"on", "true", "1", "yes", "si", "sí"}
DISABLED = {"off", "false", "0", "no"}


def switch(settings: Mapping[str, str], key: str, default: bool) -> bool:
    """Lee un on/off. Vacía: `default`. Un valor que no es on ni off es un error,
    para que un typo como `onn` no apague (o prenda) un control sin avisar."""
    raw = settings.get(key, "").strip().lower()
    if not raw:
        return default
    if raw in ENABLED:
        return True
    if raw in DISABLED:
        return False
    raise ConfigError(f"valor inválido para {key}={raw!r}: usar on u off")


def role_settings(settings: Mapping[str, str], prefix: str, *, role: str, disable_hint: str,
                  reserved: Callable[[str], bool]) -> dict[str, str]:
    """Configuración para LLMClient.from_settings del LLM auxiliar con ese `prefix`.

    `reserved(key)` dice qué keys con el prefijo son del rol y no de sus proveedores
    (prompt, umbrales, interruptores...). Cualquier otra key con el prefijo que no sea
    un proveedor o una opción de proveedor es un error. Lanza ConfigError con todas las
    keys obligatorias que falten (nunca muestra valores)."""
    own: dict[str, str] = {}
    for key, raw in settings.items():
        if not key.startswith(prefix) or reserved(key):
            continue
        name = key.removeprefix(prefix)
        if name not in PROVIDER_SLOTS and not PROVIDER_OPTION.fullmatch(name):
            raise ConfigError(f"{key} no es una configuración del {role}. Se puede definir "
                              f"{', '.join(prefix + s for s in PROVIDER_SLOTS)} y "
                              f"{prefix}<PROVEEDOR>_(MODEL|API_KEY|PRICE_INPUT|PRICE_OUTPUT|TIMEOUT_S|EFFORT"
                              f"|REFUSAL_FALLBACK_MODEL)")
        if raw.strip():
            own[name] = raw.strip()

    optional = own.get("OPTIONAL_PROVIDER", "")
    if optional.lower() in DISABLED | {"none"}:
        optional = ""
    providers = [own.get("PRIMARY_PROVIDER", ""), own.get("SECONDARY_PROVIDER", "")]
    missing = [prefix + slot for slot, name in zip(PROVIDER_SLOTS, providers) if not name]
    providers = [n.lower() for n in providers + [optional] if n]
    missing += [f"{prefix}{n.upper()}_{option}" for n in providers for option in ("MODEL", "API_KEY")
                if f"{n.upper()}_{option}" not in own]
    if missing:
        raise ConfigError(f"falta configurar el {role}: {', '.join(missing)} ({disable_hint})")

    # Modelos, API keys, precios, effort y timeouts del categorizador no aplican.
    # (GROQ_API_KEY también se descarta: si no, from_settings la usaría para Groq.)
    conf = {k: v for k, v in settings.items() if not PROVIDER_OPTION.fullmatch(k)}
    conf["LLM_PRIMARY_PROVIDER"], conf["LLM_SECONDARY_PROVIDER"] = providers[0], providers[1]
    conf["LLM_OPTIONAL_PROVIDER"] = optional
    conf.update({name: value for name, value in own.items() if name not in PROVIDER_SLOTS})
    return conf


def int_setting(settings: Mapping[str, str], key: str, default: int, minimum: int = 1) -> int:
    """Entero >= `minimum` (p. ej. max_tokens). Vacía: `default`."""
    raw = settings.get(key, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as e:
        raise ConfigError(f"valor inválido para {key}={raw!r}: tiene que ser un entero") from e
    if value < minimum:
        raise ConfigError(f"valor inválido para {key}={raw!r}: tiene que ser >= {minimum}")
    return value


def temperature_setting(settings: Mapping[str, str], key: str, default: float | None) -> float | None:
    """Temperatura de 0 a 2. Vacía o "default": `default` (None = la del proveedor).
    Anthropic no la usa: los modelos Claude actuales rechazan valores distintos al default."""
    raw = settings.get(key, "").strip().lower()
    if not raw:
        return default
    if raw == "default":
        return None
    try:
        value = float(raw)
    except ValueError as e:
        raise ConfigError(f"valor inválido para {key}={raw!r}: tiene que ser un número de 0 a 2") from e
    if not (0 <= value <= 2):
        raise ConfigError(f"valor inválido para {key}={raw!r}: tiene que estar entre 0 y 2")
    return value


def valid_threshold(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not (0 < value <= 1):
        raise ConfigError(f"el umbral {name} debe ser un número entre 0 y 1 (sin incluir 0): {value!r}")
    return float(value)  # 0 < NaN es False: también lo descarta


def threshold_setting(settings: Mapping[str, str], key: str) -> float | None:
    """Umbral de 0 a 1 (sin incluir 0) leído de `key`; None si está vacía."""
    raw = settings.get(key, "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError as e:
        raise ConfigError(f"valor inválido para {key}={raw!r}") from e
    if not (0 < value <= 1):
        raise ConfigError(f"valor inválido para {key}={raw!r}: tiene que estar entre 0 y 1 (sin incluir 0)")
    return value


def category_thresholds(settings: Mapping[str, str], prefix: str) -> dict[str, float]:
    """`<prefix>PRIVACY_LEAK=0.5` -> {"privacy_leak": 0.5}. Las vacías se ignoran."""
    out = {}
    for key in settings:
        if key.startswith(prefix):
            value = threshold_setting(settings, key)
            if value is not None:
                out[key.removeprefix(prefix).lower()] = value
    return out


def check_categories(thresholds: Mapping[str, float], categories: tuple[str, ...]) -> dict[str, float]:
    """Valida los umbrales por categoría: categorías conocidas y valores de 0 a 1."""
    unknown = sorted(set(thresholds) - set(categories))
    if unknown:
        raise ConfigError(f"categorías desconocidas en los umbrales: {', '.join(unknown)} "
                          f"(válidas: {', '.join(categories)})")
    return {c: valid_threshold(v, c) for c, v in thresholds.items()}
