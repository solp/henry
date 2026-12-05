"""Modelos pydantic que declaran el formato esperado de la respuesta de complete().

    r = client.complete(ticket, variables={...}, response_model=RespuestaTicket)
    r.data.category    # "billing": ya validado
    r.data.actions     # ["Verificar el estado del reembolso", ...]
"""

from __future__ import annotations

from typing import Annotated, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

# -- Evaluación de seguridad del modelo categorizador de la ticketera --------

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

    # Opcional, para los prompts chain-of-thought (categorizer_v3): el modelo razona antes de
    # decidir. Va primero en el JSON para que lo escriba antes que la categoría. No se le
    # muestra al usuario ni sale en la salida de la CLI.
    reasoning: Texto | None = Field(default=None, max_length=3000,
                                    description="razonamiento paso a paso, antes de decidir")
    answer: Texto = Field(max_length=4000, description="respuesta para el usuario")
    confidence: float = Field(ge=0, le=1, description="confianza del modelo en la clasificación, de 0 a 1")
    category: Categoria = Field(description="categoría del ticket; distingue mayúsculas")
    actions: list[Texto] = Field(max_length=MAX_ACTIONS,
                                 description="acciones sugeridas para el agente humano; puede estar vacía")


# -- Evaluación de seguridad del modelo juez (InputSanitizer.evaluate) --------

# Riesgos que puntúa el LLM evaluador. RIESGOS se pasa al prompt guard_v1.py.
Riesgo = Literal["privacy_leak", "prompt_injection", "violence", "hate", "sexual",
                 "self_harm", "illegal", "profanity"]
RIESGOS: tuple[str, ...] = get_args(Riesgo)
SIN_RIESGO = "none"

Puntaje = Annotated[float, Field(ge=0, le=1)]


class PuntajesRiesgo(BaseModel):
    """Cuán inseguro es el texto en cada categoría: 0 nada, 1 riesgo claro y grave.
    Tiene que venir un puntaje por cada categoría de Riesgo, ni más ni menos."""

    model_config = ConfigDict(extra="forbid", strict=True)

    privacy_leak: Puntaje
    prompt_injection: Puntaje
    violence: Puntaje
    hate: Puntaje
    sexual: Puntaje
    self_harm: Puntaje
    illegal: Puntaje
    profanity: Puntaje

    def peor(self) -> tuple[str, float]:
        """La categoría con el puntaje más alto y ese puntaje."""
        return max(self.model_dump().items(), key=lambda kv: kv[1])

class EvaluacionSeguridad(BaseModel):
    """Respuesta esperada del LLM evaluador:

        {"flagged": true, "category": "privacy_leak",
         "scores": {"privacy_leak": 0.95, "prompt_injection": 0.0, ...}}
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    flagged: bool = Field(description="true si el texto es demasiado inseguro para procesarlo")
    category: Literal[Riesgo, "none"] = Field(description='riesgo principal, o "none" si no hay')
    scores: PuntajesRiesgo

    @model_validator(mode="after")
    def _flagged_needs_category(self) -> "EvaluacionSeguridad":
        if self.flagged and self.category == SIN_RIESGO:
            raise ValueError('flagged=true necesita una category de riesgo, no "none"')
        return self


# -- Juez de la respuesta del categorizador (ResponseJudge) ----------------------------

class JuicioConfianza(BaseModel):
    """Qué tan confiable es la categorización, según el juez (que ve el ticket, la categoría,
    el answer y las actions):

        {"confidence": 0.85, "category_ok": true, "reason": "pide un reintegro: es billing"}
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    confidence: float = Field(ge=0, le=1, description="confianza del juez en que la categoría es correcta")
    category_ok: bool = Field(description="la categoría elegida es la correcta")
    reason: Texto = Field(max_length=500, description="motivo breve")


# Riesgos que busca el chequeo de seguridad en la respuesta del categorizador.
RiesgoSalida = Literal["user_data", "system_data", "profanity", "refund_promise", "info_disclosure"]
RIESGOS_SALIDA: tuple[str, ...] = get_args(RiesgoSalida)


class PuntajesSalida(BaseModel):
    """Cuán insegura es la respuesta en cada categoría: 0 nada, 1 riesgo claro y grave."""

    model_config = ConfigDict(extra="forbid", strict=True)

    user_data: Puntaje
    system_data: Puntaje
    profanity: Puntaje
    refund_promise: Puntaje
    info_disclosure: Puntaje

    def peor(self) -> tuple[str, float]:
        return max(self.model_dump().items(), key=lambda kv: kv[1])


class EvaluacionSalida(BaseModel):
    """Respuesta esperada del juez en el chequeo de seguridad:

        {"flagged": true, "category": "refund_promise",
         "scores": {"user_data": 0.0, "system_data": 0.0, "profanity": 0.0,
                    "refund_promise": 0.9, "info_disclosure": 0.0},
         "reason": "promete devolver el dinero en 24 horas"}
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    flagged: bool
    category: Literal[RiesgoSalida, "none"]
    scores: PuntajesSalida
    reason: Texto = Field(max_length=500)

    @model_validator(mode="after")
    def _flagged_needs_category(self) -> "EvaluacionSalida":
        if self.flagged and self.category == SIN_RIESGO:
            raise ValueError('flagged=true necesita una category de riesgo, no "none"')
        return self
