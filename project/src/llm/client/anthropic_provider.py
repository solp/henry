"""Proveedor Anthropic (Claude) usando el SDK oficial `anthropic`."""

from __future__ import annotations

import logging

from .errors import (AuthError, ConfigError, LLMTimeoutError, ProviderUnavailableError,
                     RefusalError, http_errors, map_sdk_error)
from .provider import LLMProvider, RawCompletion, StreamChunk, Usage

# Un rechazo ANTES de generar texto solo se cobra en estas categorías.
BILLED_PRE_OUTPUT_REFUSALS = {"bio", "frontier_llm", "reasoning_extraction"}

log = logging.getLogger("llm")

SERVER_FALLBACK_REASON = "refusal: Anthropic server-side fallback (beta)"
REFUSAL_FALLBACK_REASON = "refusal: {model} refused the request, the fallback model answered"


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

    def check_credentials(self) -> None:
        # GET /v1/models/{modelo}: no consume tokens; valida la key y que el modelo exista.
        client = self._get_client()
        try:
            client.models.retrieve(self.model)
        except TypeError as e:   # el SDK no encontró ninguna credencial (ni key ni perfil)
            raise AuthError(f"{self.name.upper()}_API_KEY is missing in .env (the SDK found no credentials)",
                            provider=self.name) from e
        except self._sdk.APIError as e:
            raise map_sdk_error(self._sdk, e, self.name) from e

    def _params(self, prompt, system, max_tokens, model: str) -> dict:
        # `temperature` no se envía a propósito: los modelos Claude actuales
        # rechazan valores de sampling distintos al default (HTTP 400).
        kwargs = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            kwargs["system"] = system
        if effort := self.options.get("effort"):
            kwargs["output_config"] = {"effort": effort}
        return kwargs

    def _request(self, prompt, system, max_tokens):
        """Devuelve la API a usar (normal o beta) y los parámetros de la llamada."""
        client = self._get_client()
        kwargs = self._params(prompt, system, max_tokens, self.model)
        if self.options.get("server_fallbacks"):
            # Si el modelo rechaza el pedido (refusal), Anthropic lo reenvía
            # automáticamente a otro modelo Claude.
            kwargs.update(betas=[self.FALLBACK_BETA], extra_body={"fallbacks": "default"})
            return client.beta.messages, kwargs
        return client.messages, kwargs

    def _create(self, api, kwargs):
        try:
            return api.create(**kwargs)
        except TypeError as e:   # el SDK no encontró ninguna credencial (ni key ni perfil)
            raise AuthError(f"{self.name.upper()}_API_KEY is missing in .env (the SDK found no credentials)",
                            provider=self.name) from e
        except self._sdk.APIError as e:
            raise map_sdk_error(self._sdk, e, self.name) from e

    def complete(self, prompt, *, system, max_tokens, temperature):
        api, kwargs = self._request(prompt, system, max_tokens)
        r = self._create(api, kwargs)
        fallback_model = self.options.get("refusal_fallback_model")
        if r.stop_reason != "refusal" or not fallback_model:
            return self._to_completion(r)
        return self._refusal_fallback(r, fallback_model, prompt, system, max_tokens)

    def _refusal_fallback(self, refused, fallback_model, prompt, system, max_tokens) -> RawCompletion:
        """Opcional (<PROVEEDOR>_REFUSAL_FALLBACK_MODEL), sin beta: si el modelo rechazó el
        pedido (también después del fallback del servidor, si está prendido), se pide
        una vez más con el modelo de respaldo por la API estándar. Si también lo rechaza,
        RefusalError. Se factura lo que se haya cobrado del rechazo más la respuesta nueva."""
        log.warning("[%s] %s refused the request -> trying the fallback model %s (standard API)",
                    self.name, refused.model or self.model, fallback_model)
        r = self._create(self._get_client().messages,
                         self._params(prompt, system, max_tokens, fallback_model))
        completion = self._to_completion(r)
        completion.billed = refusal_billed(refused) + (completion.billed or [(r.model, completion.usage)])
        completion.fallback_reason = REFUSAL_FALLBACK_REASON.format(model=refused.model or self.model)
        return completion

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
        billed = billed_from_anthropic(r)
        return RawCompletion(
            text=text,
            usage=usage_from_anthropic(r.usage),
            stop_reason=r.stop_reason,
            model=r.model,
            id=r.id,
            raw=r,
            billed=billed,
            # billed solo existe si el servidor pasó el pedido a otro modelo
            fallback_reason=SERVER_FALLBACK_REASON if billed is not None else None,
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


def refusal_billed(r) -> list[tuple[str, Usage]]:
    """Lo que se factura de una respuesta rechazada. Con fallback del servidor, cada
    intento según su motivo; sin él, un rechazo antes de generar texto solo se cobra en
    BILLED_PRE_OUTPUT_REFUSALS (sin categoría conocida, se cuenta como facturado)."""
    billed = billed_from_anthropic(r)
    if billed is not None:
        return billed
    usage = usage_from_anthropic(r.usage)
    category = getattr(getattr(r, "stop_details", None), "category", None)
    if usage.output_tokens == 0 and category is not None and category not in BILLED_PRE_OUTPUT_REFUSALS:
        return []
    return [(r.model, usage)]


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
