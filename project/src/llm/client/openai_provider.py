"""Proveedor OpenAI usando el SDK oficial `openai`."""

from __future__ import annotations

import logging

from .errors import (AuthError, BadRequestError, ConfigError, LLMTimeoutError, ProviderUnavailableError,
                     RefusalError, http_errors, map_sdk_error)
from .provider import GROQ_BASE_URL, LLMProvider, RawCompletion, StreamChunk, Usage

log = logging.getLogger("llm")


class OpenAIProvider(LLMProvider):
    _client = None

    def _get_client(self):
        if self._client is None:
            try:
                import openai
            except ImportError as e:
                raise ConfigError(f"SDK no instalado: {e}", provider=self.name) from e
            base_url = self.options.get("base_url")
            if not self.api_key:
                key = "GROQ_API_KEY" if base_url == GROQ_BASE_URL else f"{self.name.upper()}_API_KEY"
                raise AuthError(f"falta {key} en el .env", provider=self.name)
            # max_retries=0: los reintentos los controla LLMClient, no el SDK.
            self._sdk = openai
            self._client = openai.OpenAI(base_url=base_url, api_key=self.api_key,
                                         timeout=self.timeout_s, max_retries=0)
        return self._client

    def check_credentials(self) -> None:
        # GET {base_url}/models (OpenAI, Groq y compatibles): no consume tokens. Se usa la
        # lista y no /models/{modelo} porque el SDK codifica la "/" de nombres como
        # "openai/gpt-oss-120b" y Groq responde 404 aunque el modelo exista.
        client = self._get_client()
        try:
            ids = {m.id for m in client.models.list()}
        except self._sdk.APIError as e:
            raise map_sdk_error(self._sdk, e, self.name) from e
        if self.model not in ids and f"models/{self.model}" not in ids:   # Gemini lista "models/<id>"
            raise BadRequestError(f"el modelo {self.model} no está en la lista de modelos de la API "
                                  f"(o la key no tiene acceso)", provider=self.name, status_code=404)

    def _request(self, prompt, system, max_tokens, temperature) -> dict:
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        kwargs = {"model": self.model, "messages": messages, "max_completion_tokens": max_tokens}
        if temperature is not None:
            kwargs["temperature"] = temperature
        return kwargs

    def complete(self, prompt, *, system, max_tokens, temperature):
        client = self._get_client()
        kwargs = self._request(prompt, system, max_tokens, temperature)
        # complete() siempre pide JSON; el cliente lo valida con json.loads.
        kwargs["response_format"] = {"type": "json_object"}
        try:
            r = client.chat.completions.create(**kwargs)
        except self._sdk.APIError as e:
            raise map_sdk_error(self._sdk, e, self.name) from e

        choice = r.choices[0]
        refusal = getattr(choice.message, "refusal", None)
        if refusal:
            raise RefusalError(refusal, provider=self.name)
        return RawCompletion(
            text=choice.message.content or "",
            usage=usage_from_openai(r.usage),
            stop_reason=choice.finish_reason,
            model=r.model,
            id=r.id,
            raw=r,
        )

    def stream(self, prompt, *, system, max_tokens, temperature):
        client = self._get_client()
        kwargs = self._request(prompt, system, max_tokens, temperature)
        kwargs["stream"] = True
        # Sin esto, el stream no informa tokens y no se podría calcular el costo.
        kwargs["stream_options"] = {"include_usage": True}

        timeout_errors, transport_errors = http_errors()
        chunks, text, refusal = [], [], []
        usage = stop_reason = model = response_id = None
        try:
            with client.chat.completions.create(**kwargs) as response:
                for chunk in response:
                    chunks.append(chunk)
                    model = chunk.model or model
                    response_id = chunk.id or response_id
                    # El último fragmento trae el uso y no tiene `choices`.
                    if chunk.usage is not None:
                        usage = chunk.usage
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    stop_reason = choice.finish_reason or stop_reason
                    if choice.delta and getattr(choice.delta, "refusal", None):
                        refusal.append(choice.delta.refusal)
                    if choice.delta and choice.delta.content:
                        text.append(choice.delta.content)
                        yield StreamChunk(text=choice.delta.content)
        except timeout_errors as e:
            raise LLMTimeoutError(f"timeout durante el stream: {e}", provider=self.name) from e
        except transport_errors as e:
            raise ProviderUnavailableError(f"stream interrumpido: {e}", provider=self.name) from e
        except self._sdk.APIError as e:
            raise map_sdk_error(self._sdk, e, self.name) from e

        if refusal:
            raise RefusalError("".join(refusal), provider=self.name)
        if stop_reason is None:
            raise ProviderUnavailableError("el stream terminó sin finish_reason", provider=self.name)
        if usage is None:
            log.warning("[%s] the stream reported no usage: cost set to 0", self.name)
        yield StreamChunk(completion=RawCompletion(
            text="".join(text),
            usage=usage_from_openai(usage),
            stop_reason=stop_reason,
            model=model,
            id=response_id,
            raw=chunks,
        ))


def usage_from_openai(u) -> Usage:
    """OpenAI incluye los tokens cacheados dentro de prompt_tokens: se separan
    para que `input_tokens` sea solo lo no cacheado (igual que en Anthropic)."""
    if u is None:
        return Usage()
    cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", None) or 0
    reasoning = getattr(getattr(u, "completion_tokens_details", None), "reasoning_tokens", None)
    return Usage(
        input_tokens=(u.prompt_tokens or 0) - cached,
        output_tokens=u.completion_tokens or 0,
        cache_read_tokens=cached,
        reasoning_tokens=reasoning,
    )
