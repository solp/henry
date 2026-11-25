"""Modelos pydantic que declaran el formato esperado de la respuesta de complete().

    r = client.complete(ticket, variables={...}, response_model=ClasificacionTicket)
    r.data.categoria  # "billing": ya validado
"""

from __future__ import annotations

from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

# Las categorías válidas se declaran una sola vez, acá. CATEGORIAS sale del mismo tipo,
# para pasárselas al template de sistema sin repetir la lista.
Categoria = Literal["billing", "technical", "account", "other"]
CATEGORIAS: tuple[str, ...] = get_args(Categoria)


class ClasificacionTicket(BaseModel):
    """Respuesta esperada: {"categoria": "<una de las categorías válidas>"} y nada más."""

    model_config = ConfigDict(
        extra="forbid",  # rechaza campos de más, por ejemplo {"categoria": ..., "motivo": ...}
        strict=True,     # sin conversiones: 1 o null no se aceptan como texto
    )

    categoria: Categoria = Field(description="categoría del ticket; distingue mayúsculas")
