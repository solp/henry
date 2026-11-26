"""Modelos pydantic que declaran el formato esperado de la respuesta de complete().

    r = client.complete(ticket, variables={...}, response_model=RespuestaTicket)
    r.data.category    # "billing": ya validado
    r.data.actions     # ["Verificar el estado del reembolso", ...]
"""

from __future__ import annotations

from typing import Annotated, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

# Las categorías válidas se declaran una sola vez, acá. CATEGORIAS sale del mismo tipo,
# para pasárselas al template de sistema sin repetir la lista.
Categoria = Literal["billing", "technical", "account", "other"]
CATEGORIAS: tuple[str, ...] = get_args(Categoria)

# Texto sin espacios de más y no vacío.
Texto = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

MAX_ACTIONS = 10


class RespuestaTicket(BaseModel):
    """Respuesta esperada del modelo:

        {"answer": "...", "confidence": 0.87, "category": "billing", "actions": ["...", "..."]}
    """

    model_config = ConfigDict(
        extra="forbid",  # rechaza campos de más
        strict=True,     # sin conversiones: "0.9" o true no valen como número, 1 no vale como texto
    )

    answer: Texto = Field(max_length=4000, description="respuesta para el usuario")
    confidence: float = Field(ge=0, le=1, description="confianza del modelo en la clasificación, de 0 a 1")
    category: Categoria = Field(description="categoría del ticket; distingue mayúsculas")
    actions: list[Texto] = Field(max_length=MAX_ACTIONS,
                                 description="acciones sugeridas para el agente humano; puede estar vacía")
