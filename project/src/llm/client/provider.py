"""Contrato de los proveedores: interfaz, formato de respuesta, uso, precios y registro."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Generator


# ---------------------------------------------------------------------------
# Uso y precios
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Usage:
    """Tokens consumidos por una llamada, normalizados entre proveedores.

    `input_tokens` son los de entrada SIN caché (a precio normal); los leídos o
    escritos en caché van aparte porque se facturan distinto. Cada proveedor
    es responsable de traducir sus campos a este formato.
    """
    input_tokens: int = 0
    output_tokens: int = 0              # incluye razonamiento/thinking
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int | None = None  # parte de output_tokens, si el proveedor lo informa

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens + self.output_tokens

    def __add__(self, other: Usage) -> Usage:
        r = (None if self.reasoning_tokens is None and other.reasoning_tokens is None
             else (self.reasoning_tokens or 0) + (other.reasoning_tokens or 0))
        return Usage(self.input_tokens + other.input_tokens,
                     self.output_tokens + other.output_tokens,
                     self.cache_read_tokens + other.cache_read_tokens,
                     self.cache_write_tokens + other.cache_write_tokens,
                     r)

    def to_dict(self) -> dict:
        return {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "cache_read_tokens": self.cache_read_tokens, "cache_write_tokens": self.cache_write_tokens,
                "reasoning_tokens": self.reasoning_tokens, "total_tokens": self.total_tokens}


@dataclass(frozen=True)
class Price:
    """USD por millón de tokens. Si no se indican precios de caché, se usa el de input."""
    input_per_mtok: float
    output_per_mtok: float
    cache_read_per_mtok: float | None = None
    cache_write_per_mtok: float | None = None

    def cost(self, usage: Usage) -> float:
        cache_read = self.input_per_mtok if self.cache_read_per_mtok is None else self.cache_read_per_mtok
        cache_write = self.input_per_mtok if self.cache_write_per_mtok is None else self.cache_write_per_mtok
        return (usage.input_tokens * self.input_per_mtok
                + usage.output_tokens * self.output_per_mtok
                + usage.cache_read_tokens * cache_read
                + usage.cache_write_tokens * cache_write) / 1_000_000


# ---------------------------------------------------------------------------
# Respuesta e interfaz
# ---------------------------------------------------------------------------
@dataclass
class RawCompletion:
    """Lo que devuelve un proveedor, ya en formato neutro."""
    text: str
    usage: Usage
    stop_reason: str | None = None
    model: str | None = None  # modelo que realmente respondió (puede diferir por fallback del server)
    id: str | None = None     # id de la respuesta en el proveedor (útil para soporte/logs)
    raw: Any = field(default=None, repr=False, compare=False)  # respuesta original del SDK
    # Tokens facturados por modelo, si hubo más de un intento (fallback del server).
    # Si es None, se factura `usage` al precio de `model`.
    billed: list[tuple[str, Usage]] | None = None
    # Si respondió otro modelo del mismo proveedor (rechazo + fallback), por qué.
    fallback_reason: str | None = None


@dataclass
class StreamChunk:
    """Un elemento del stream: un fragmento de texto o, al final, la respuesta completa."""
    text: str = ""
    completion: RawCompletion | None = None  # solo en el último: tokens, modelo, stop_reason


class LLMProvider(ABC):
    """Contrato que cumple cada proveedor. Para agregar uno nuevo (Gemini,
    Mistral, un modelo local...) se implementan `complete` y `stream`, y se
    registra en `provider_types()`; el cliente no cambia."""

    def __init__(self, name: str, model: str, *, timeout_s: float = 60.0,
                 api_key: str | None = None, **options):
        self.name = name
        self.model = model
        self.timeout_s = timeout_s
        self.api_key = api_key
        self.options = options

    @abstractmethod
    def complete(self, prompt: str, *, system: str | None, max_tokens: int,
                 temperature: float | None) -> RawCompletion:
        """Devuelve el mensaje completo. Hace UNA llamada (sin reintentos: eso
        es trabajo del cliente). Debe lanzar solo LLMError."""

    @abstractmethod
    def stream(self, prompt: str, *, system: str | None, max_tokens: int,
               temperature: float | None) -> Generator[StreamChunk, None, None]:
        """Devuelve los fragmentos de a uno; el último trae `completion`.
        Hace UNA llamada. Debe lanzar solo LLMError."""

    def check_credentials(self) -> None:
        """Verifica, sin generar tokens, que el proveedor acepta la API key y conoce el
        modelo. Lanza LLMError si no (AuthError: key rechazada; 404: modelo inexistente).
        NotImplementedError: el proveedor no sabe verificarlo."""
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Registro de proveedores, modelos y precios por defecto
# ---------------------------------------------------------------------------
# Tipos de proveedor: son los valores válidos de <PROVEEDOR>_TYPE en el .env.
PROVIDER_ANTHROPIC = "anthropic"
PROVIDER_OPENAI = "openai"

# Los proveedores de tipo `openai` usan Groq, que es compatible con el SDK de OpenAI.
# Se cambia con <PROVEEDOR>_BASE_URL.
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


def provider_types() -> dict[str, type[LLMProvider]]:
    """Registro tipo -> clase. Para sumar un proveedor, agregarlo acá."""
    from .anthropic_provider import AnthropicProvider
    from .openai_provider import OpenAIProvider

    return {PROVIDER_OPENAI: OpenAIProvider, PROVIDER_ANTHROPIC: AnthropicProvider}


# Modelo por defecto de cada tipo (se pisa con <PROVEEDOR>_MODEL).
DEFAULT_MODELS = {
    PROVIDER_ANTHROPIC: "claude-opus-5-5",
    PROVIDER_OPENAI: "openai/gpt-oss-20b",  # modelo de Groq
}

# USD por millón de tokens. Verificar contra las páginas oficiales.
# Para un modelo que no esté acá: <PROVEEDOR>_PRICE_INPUT / <PROVEEDOR>_PRICE_OUTPUT.
DEFAULT_PRICING: dict[str, Price] = {
    "claude-opus-5-5": Price(4.00, 20.00, cache_read_per_mtok=0.20),
    "claude-sonnet-5-5": Price(2.00, 10.00, cache_read_per_mtok=0.20),
    "claude-haiku-5-5": Price(0.10, 0.50),  # hasta 100K tokens de prompt
    "gpt-4.1-mini": Price(0.40, 1.60),      # verificar en openai.com/api/pricing
    # Groq: console.groq.com/docs/models. La caché tiene 50% de descuento sobre la entrada.
    "openai/gpt-oss-20b": Price(0.075, 0.30, cache_read_per_mtok=0.0375),
    "openai/gpt-oss-120b": Price(0.15, 0.60, cache_read_per_mtok=0.075),
    "gemini-3.5-flash-lite":Price(0,0, cache_read_per_mtok=0.075),
    "gemini-2.5-flash": Price(0.2, 0.60, cache_read_per_mtok=0.075), ##inventado con fines practicos
    "qwen/qwen3.8-27b": Price(0.1, 0.60, cache_read_per_mtok=0.075), ##inventado con fines practicos
}
