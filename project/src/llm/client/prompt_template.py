"""Template del prompt de sistema, con variables `{nombre}` que se reciben en cada llamada."""

from __future__ import annotations

import string
from typing import Any, Mapping

from .errors import ConfigError, PromptVariablesError


class PromptTemplate:
    """Valida el template al crearse y arma el texto final con `render`.

    Solo admite variables simples como `{empresa}`. Para escribir una llave
    literal se usa `{{` y `}}`. Los valores se insertan tal cual: si un valor
    contiene llaves, no se interpreta como otra variable.
    """

    def __init__(self, text: str):
        self.text = text
        self.variables = self._parse_variables(text)

    @staticmethod
    def _parse_variables(text: str) -> frozenset[str]:
        try:
            fields = list(string.Formatter().parse(text))
        except ValueError as e:
            raise ConfigError(f"template inválido: {e}. Las llaves literales van como {{{{ y }}}}") from e
        names = set()
        for _, name, spec, conversion in fields:
            if name is None:
                continue
            if not name.isidentifier() or spec or conversion:
                raise ConfigError(f"variable inválida en el template: {{{name}}}. Usá {{nombre}}")
            names.add(name)
        return frozenset(names)

    def render(self, values: Mapping[str, Any] | None = None) -> str:
        """Devuelve el prompt final. Todas las variables son obligatorias y no se admiten extras."""
        values = dict(values or {})
        missing = sorted(n for n in self.variables if values.get(n) is None)
        unknown = sorted(set(values) - self.variables)
        if missing or unknown:
            detail = []
            if missing:
                detail.append(f"faltan: {', '.join(missing)}")
            if unknown:
                detail.append(f"no existen en el template: {', '.join(unknown)}")
            raise PromptVariablesError(f"variables del prompt inválidas ({'; '.join(detail)})")
        return self.text.format_map({name: _to_text(value) for name, value in values.items()})


def _to_text(value: Any) -> str:
    """Las listas se escriben separadas por coma: `billing, technical`."""
    if isinstance(value, (list, tuple)):
        return ", ".join(str(item) for item in value)
    return str(value)
