"""Proveedor Anthropic (Claude) usando el SDK oficial `anthropic`."""

from __future__ import annotations

from .errors import (AuthError, ConfigError, LLMTimeoutError, ProviderUnavailableError,
                     RefusalError, http_errors, map_sdk_error)
from .provider import LLMProvider, RawCompletion, StreamChunk, Usage

# Un rechazo ANTES de generar texto solo se cobra en estas categorías.
BILLED_PRE_OUTPUT_REFUSALS = {"bio", "frontier_llm", "reasoning_extraction"}


class AnthropicProvider(LLMProvider):
    _client = None
    FALLBACK_BETA = "server-side-fallback-2026-07-01"

    def _get_client(self):
        if self._client is None:
            try:
                import anthropic
            except ImportError as e:
                raise ConfigError(f"SDK no instalado: {e}", provider=self.name) from e
            # Si no hay API key, el SDK intenta otras credenciales (perfil de `ant auth login`).
            # max_retries=0: los reintentos los controla LLMClient, no el SDK.
            self._sdk = anthropic
            try:
                self._client = anthropic.Anthropic(api_key=self.api_key, timeout=self.timeout_s, max_retries=0)
            except anthropic.AnthropicError as e:
                raise AuthError(str(e), provider=self.name) from e
        return self._client

    def _request(self, prompt, system, max_tokens):
        """Devuelve la API a usar (normal o beta) y los parámetros de la llamada."""
        # `temperature` no se envía a propósito: los modelos Claude actuales
        # rechazan valores de sampling distintos al default (HTTP 400).
        client = self._get_client()
        kwargs = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            kwargs["system"] = system
        if effort := self.options.get("effort"):
            kwargs["output_config"] = {"effort": effort}
        if self.options.get("server_fallbacks"):
            # Si el modelo rechaza el pedido (refusal), Anthropic lo reenvía
            # automáticamente a otro modelo Claude.
            kwargs.update(betas=[self.FALLBACK_BETA], extra_body={"fallbacks": "default"})
            return client.beta.messages, kwargs
        return client.messages, kwargs

    def complete(self, prompt, *, system, max_tokens, temperature):
        api, kwargs = self._request(prompt, system, max_tokens)
        try:
            r = api.create(**kwargs)
        except self._sdk.APIError as e:
            raise map_sdk_error(self._sdk, e, self.name) from e
        return self._to_completion(r)

    def stream(self, prompt, *, system, max_tokens, temperature):
        api, kwargs = self._request(prompt, system, max_tokens)
        timeout_errors, transport_errors = http_errors()
        try:
            with api.stream(**kwargs) as response:
                for text in response.text_stream:
                    yield StreamChunk(text=text)
                r = response.get_final_message()
        except timeout_errors as e:
            raise LLMTimeoutError(f"timeout durante el stream: {e}", provider=self.name) from e
        except transport_errors as e:
            raise ProviderUnavailableError(f"stream interrumpido: {e}", provider=self.name) from e
        except self._sdk.APIError as e:
            raise map_sdk_error(self._sdk, e, self.name) from e

        # Si la conexión se cierra sin error, el SDK devuelve un mensaje incompleto.
        if r.stop_reason is None:
            raise ProviderUnavailableError("el stream terminó sin stop_reason", provider=self.name)
        yield StreamChunk(completion=self._to_completion(r))

    def _to_completion(self, r) -> RawCompletion:
        if r.stop_reason == "refusal":
            details = getattr(r, "stop_details", None)
            raise RefusalError(f"el modelo rechazó el pedido ({getattr(details, 'category', None)})",
                               provider=self.name)
        text = "".join(b.text for b in r.content if b.type == "text")
        return RawCompletion(
            text=text,
            usage=usage_from_anthropic(r.usage),
            stop_reason=r.stop_reason,
            model=r.model,
            id=r.id,
            raw=r,
            billed=billed_from_anthropic(r),
        )


def usage_from_anthropic(u) -> Usage:
    """Anthropic ya informa input_tokens sin caché, y la caché por separado."""
    if u is None:
        return Usage()
    return Usage(
        input_tokens=u.input_tokens or 0,
        output_tokens=u.output_tokens or 0,
        cache_read_tokens=getattr(u, "cache_read_input_tokens", None) or 0,
        cache_write_tokens=getattr(u, "cache_creation_input_tokens", None) or 0,
    )


def billed_from_anthropic(r) -> list[tuple[str, Usage]] | None:
    """Tokens facturados por modelo cuando respondió un fallback del server.

    `usage` solo describe el último intento; `usage.iterations` trae todos. Cada
    modelo rechazado es una entrada `message`, y su motivo está en el bloque
    `fallback` del mismo orden. Si no se conoce el motivo, se cuenta como facturado.
    """
    iterations = getattr(r.usage, "iterations", None) or []
    if not any(entry.type == "fallback_message" for entry in iterations):
        return None
    triggers = [b.trigger for b in r.content if b.type == "fallback"]
    billed, declined = [], 0
    for entry in iterations:
        if entry.type == "message":
            trigger = triggers[declined] if declined < len(triggers) else None
            declined += 1
            if (entry.output_tokens == 0 and trigger is not None
                    and trigger.category not in BILLED_PRE_OUTPUT_REFUSALS):
                continue
        billed.append((getattr(entry, "model", None) or r.model, usage_from_anthropic(entry)))
    return billed
