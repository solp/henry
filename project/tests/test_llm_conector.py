"""Tests del conector con proveedores falsos: no llaman a ninguna API ni gastan dinero.

Ejecutar:  python -m unittest discover -s project/tests -v
"""
import contextlib
import io
import json
import logging
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm.client import client as lc  # noqa: E402
from llm.client.anthropic_provider import AnthropicProvider  # noqa: E402
from llm.client.prompt_template import PromptTemplate  # noqa: E402
from llm.guardrails.schemas import CATEGORIAS, MAX_ACTIONS, RespuestaTicket  # noqa: E402
from pydantic import ValidationError  # noqa: E402
from config.config import (  # noqa: E402
    REQUIRES_SYSTEM_PROMPT_KEY,
    SYSTEM_PROMPT_FILE_KEY,
    load_env_file,
    load_system_prompt,
    requires_system_prompt,
)

PRICING = {"cheap": lc.Price(1.0, 2.0), "pricey": lc.Price(100.0, 200.0)}


class FakeProvider(lc.LLMProvider):
    """Devuelve (o lanza) los elementos de `script` en orden."""

    def __init__(self, name, model="cheap", script=()):
        super().__init__(name, model)
        self.script = list(script)
        self.calls = 0
        self.systems = []  # system recibido en cada complete()

    def complete(self, prompt, *, system, max_tokens, temperature):
        self.calls += 1
        self.systems.append(system)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def stream(self, prompt, *, system, max_tokens, temperature):
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, list):  # fragmentos; puede incluir un error
            for part in item:
                if isinstance(part, Exception):
                    raise part
                yield lc.StreamChunk(text=part)
            yield lc.StreamChunk(completion=ok("".join(item)))
            return
        yield lc.StreamChunk(text=item.text)
        yield lc.StreamChunk(completion=item)


def ok(text='{"respuesta": "hola"}', i=1000, o=500, **usage):
    return lc.RawCompletion(text, lc.Usage(i, o, **usage), "end_turn", model=None, id="resp_1")


def respuesta(category="billing", **overrides) -> dict:
    """Respuesta que cumple RespuestaTicket; `overrides` cambia o agrega campos."""
    data = {"answer": "Lo revisamos y te avisamos.", "confidence": 0.9, "category": category,
            "actions": ["Revisar el caso", "Contactar al cliente"]}
    data.update(overrides)
    return data


def respuesta_json(category="billing", **overrides) -> str:
    return json.dumps(respuesta(category, **overrides))


CATEGORIA_OK = respuesta_json()  # respuesta que cumple RespuestaTicket


@contextlib.contextmanager
def capture_cli_logs(buffer):
    """Junta en `buffer` los logs INFO+ de "llm" (la CLI escribe ahí todo lo que no es la respuesta)."""
    logger = logging.getLogger("llm")
    handler = logging.StreamHandler(buffer)
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    old_level, old_propagate = logger.level, logger.propagate
    logger.setLevel(logging.INFO)
    logger.propagate = False  # que no salgan también por handlers de otros tests (stderr)
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
        logger.propagate = old_propagate


def make_client(primary, secondary=None, optional=None, **kw):
    """Si el test no define secundario, usa uno de relleno sin respuestas."""
    kw.setdefault("sleep", lambda s: None)
    return lc.LLMClient(primary, secondary or FakeProvider("relleno"), PRICING, optional=optional, **kw)


class ClientTests(unittest.TestCase):
    def test_success_and_cost(self):
        c = make_client(FakeProvider("a", script=[ok()]))
        r = c.complete("hi")
        self.assertEqual((r.text, r.provider, r.attempts), ('{"respuesta": "hola"}', "a", 1))
        self.assertEqual(r.data, {"respuesta": "hola"})
        self.assertAlmostEqual(r.cost_usd, (1000 * 1 + 500 * 2) / 1e6)
        self.assertAlmostEqual(c.spent_usd, r.cost_usd)
        self.assertEqual(r.usage, lc.Usage(1000, 500))
        self.assertEqual(r.usage.total_tokens, 1500)
        self.assertEqual(r.id, "resp_1")
        self.assertEqual(r.to_dict()["usage"]["total_tokens"], 1500)

    def test_cache_tokens_cost_and_summary(self):
        price = {"cheap": lc.Price(1.0, 2.0, cache_read_per_mtok=0.1)}
        a = FakeProvider("a", script=[ok(i=100, o=10, cache_read_tokens=1000), ok(i=100, o=10)])
        c = lc.LLMClient(a, FakeProvider("relleno"), price, sleep=lambda s: None)
        r = c.complete("hi")
        self.assertAlmostEqual(r.cost_usd, (100 * 1 + 10 * 2 + 1000 * 0.1) / 1e6)
        c.complete("hi")
        total = c.summary()["providers"]["a"]["usage"]
        self.assertEqual((total["input_tokens"], total["cache_read_tokens"], total["total_tokens"]),
                         (200, 1000, 1220))

    def test_retries_transient_errors(self):
        sleeps = []
        a = FakeProvider("a", script=[lc.ProviderUnavailableError("503", retry_after_s=3),
                                      lc.ProviderUnavailableError("529"), ok()])
        c = make_client(a, sleep=sleeps.append)
        r = c.complete("hi")
        self.assertEqual(r.attempts, 3)
        self.assertEqual(len(sleeps), 2)
        self.assertGreaterEqual(sleeps[0], 3)  # respeta Retry-After

    def test_non_retryable_falls_back_immediately(self):
        a = FakeProvider("a", script=[lc.AuthError("bad key")])
        b = FakeProvider("b", script=[ok('{"desde": "b"}')])
        r = make_client(a, b).complete("hi")
        self.assertEqual((r.provider, a.calls), ("b", 1))

    def test_falls_back_after_exhausting_retries(self):
        a = FakeProvider("a", script=[lc.LLMTimeoutError("t")] * 3)
        b = FakeProvider("b", script=[ok()])
        c = make_client(a, b, max_retries=2)
        self.assertEqual(c.complete("hi").provider, "b")
        self.assertEqual(a.calls, 3)
        self.assertEqual(c.summary()["providers"]["a"]["errors"], 3)

    def test_all_fail(self):
        c = make_client(FakeProvider("a", script=[lc.BadRequestError("x")]),
                        FakeProvider("b", script=[lc.RefusalError("no")]))
        with self.assertRaises(lc.AllProvidersFailedError) as cm:
            c.complete("hi")
        self.assertEqual(len(cm.exception.errors), 2)

    def test_per_request_limit_skips_expensive_provider(self):
        pricey = FakeProvider("pricey", model="pricey", script=[ok()])
        cheap = FakeProvider("cheap", script=[ok()])
        c = make_client(pricey, cheap, max_cost_per_request_usd=0.01)
        self.assertEqual(c.complete("hi", max_tokens=100).provider, "cheap")
        self.assertEqual(pricey.calls, 0)

    def test_total_budget_blocks(self):
        a = FakeProvider("a", script=[ok(i=0, o=1000), ok()])
        c = make_client(a, budget_usd=0.003)
        c.complete("hi", max_tokens=1000)          # gasta 0.002
        with self.assertRaises(lc.BudgetExceededError):
            c.complete("hi", max_tokens=1000)      # 0.002 + 0.002 > 0.003
        self.assertEqual(a.calls, 1)

    def test_missing_price_fails_at_startup(self):
        with self.assertRaises(lc.ConfigError):
            make_client(FakeProvider("a", model="desconocido"))

    def test_explicit_provider_no_fallback(self):
        a = FakeProvider("a", script=[ok()])
        b = FakeProvider("b", script=[lc.AuthError("x")])
        with self.assertRaises(lc.AllProvidersFailedError):
            make_client(a, b).complete("hi", provider="b")
        self.assertEqual(a.calls, 0)

    def test_fallback_order_reaches_optional(self):
        a = FakeProvider("a", script=[lc.AuthError("x")])
        b = FakeProvider("b", script=[lc.AuthError("x")])
        o = FakeProvider("o", script=[ok()])
        c = make_client(a, b, o)
        self.assertEqual([p.name for p in c.providers], ["a", "b", "o"])
        self.assertEqual(c.complete("hi").provider, "o")

    def test_optional_not_called_when_secondary_answers(self):
        a = FakeProvider("a", script=[lc.AuthError("x")])
        b = FakeProvider("b", script=[ok()])
        o = FakeProvider("o")
        self.assertEqual(make_client(a, b, o).complete("hi").provider, "b")
        self.assertEqual(o.calls, 0)

    def test_secondary_is_required(self):
        with self.assertRaises(lc.ConfigError):
            lc.LLMClient(FakeProvider("a"), None, PRICING)

    def test_providers_must_be_distinct(self):
        with self.assertRaises(lc.ConfigError):
            make_client(FakeProvider("a"), FakeProvider("a"))


class ManualClock:
    """Reloj de prueba: solo avanza cuando el cliente "duerme"."""

    def __init__(self):
        self.now = 100.0
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def rate_limited(retry_after=None):
    return lc.RateLimitError("429", status_code=429, retry_after_s=retry_after)


class RateLimitTests(unittest.TestCase):
    def setUp(self):
        self.clock = ManualClock()

    def client(self, a, b, **kw):
        return make_client(a, b, clock=self.clock, sleep=self.clock.sleep, **kw)

    def test_goes_to_other_provider_without_waiting(self):
        a = FakeProvider("a", script=[rate_limited()])
        b = FakeProvider("b", script=[ok()])
        self.assertEqual(self.client(a, b).complete("hi").provider, "b")
        self.assertEqual((a.calls, self.clock.sleeps), (1, []))

    def test_all_limited_waits_exact_retry_after(self):
        a = FakeProvider("a", script=[rate_limited(3), ok()])
        b = FakeProvider("b", script=[rate_limited(5)])
        self.assertEqual(self.client(a, b).complete("hi").provider, "a")
        self.assertEqual(self.clock.sleeps, [3])
        self.assertEqual(b.calls, 1)

    def test_without_retry_after_uses_exponential_backoff(self):
        a = FakeProvider("a", script=[rate_limited(), rate_limited(), ok()])
        b = FakeProvider("b")
        with mock.patch("llm.client.client.random.uniform", lambda low, high: high):
            self.client(a, b).complete("hi", provider="a")
        self.assertEqual(self.clock.sleeps, [0.5, 1.0])

    def test_backoff_has_jitter(self):
        a = FakeProvider("a", script=[rate_limited(), ok()])
        self.client(a, FakeProvider("b")).complete("hi", provider="a")
        self.assertTrue(0.25 <= self.clock.sleeps[0] <= 0.5)

    def test_waits_for_first_released_provider(self):
        a = FakeProvider("a", script=[rate_limited(30)])
        b = FakeProvider("b", script=[rate_limited(), ok()])
        with mock.patch("llm.client.client.random.uniform", lambda low, high: high):
            r = self.client(a, b).complete("hi")
        self.assertEqual((r.provider, self.clock.sleeps, a.calls), ("b", [0.5], 1))

    def test_retry_after_too_long_raises_specific_error(self):
        a = FakeProvider("a", script=[rate_limited(30)])
        b = FakeProvider("b", script=[rate_limited(60)])
        with self.assertRaises(lc.RetryAfterTooLongError) as cm:
            self.client(a, b).complete("hi")
        self.assertEqual((cm.exception.provider, cm.exception.retry_after_s), ("a", 30))
        self.assertEqual(self.clock.sleeps, [])

    def test_long_retry_after_is_ok_if_other_provider_answers(self):
        a = FakeProvider("a", script=[rate_limited(30)])
        b = FakeProvider("b", script=[ok()])
        self.assertEqual(self.client(a, b).complete("hi").provider, "b")

    def test_limited_provider_is_skipped_until_released(self):
        a = FakeProvider("a", script=[rate_limited(10), ok()])
        b = FakeProvider("b", script=[ok(), ok()])
        c = self.client(a, b)
        c.complete("hi")
        self.assertEqual((c.complete("hi").provider, a.calls), ("b", 1))
        self.clock.now += 10
        self.assertEqual(c.complete("hi").provider, "a")

    def test_other_errors_are_not_waited_for(self):
        a = FakeProvider("a", script=[lc.AuthError("x")])
        b = FakeProvider("b", script=[rate_limited(1), ok()])
        self.assertEqual(self.client(a, b).complete("hi").provider, "b")
        self.assertEqual((a.calls, self.clock.sleeps), (1, [1]))

    def test_rounds_are_limited_by_max_retries(self):
        a = FakeProvider("a", script=[rate_limited(1), rate_limited(1)])
        b = FakeProvider("b", script=[rate_limited(1), rate_limited(1)])
        with self.assertRaises(lc.AllProvidersFailedError):
            self.client(a, b, max_retries=1).complete("hi")
        self.assertEqual((a.calls, b.calls, self.clock.sleeps), (2, 2, [1]))

    def test_stream_uses_same_rules(self):
        a = FakeProvider("a", script=[rate_limited(1), ["ok"]])
        b = FakeProvider("b", script=[rate_limited(2)])
        s = self.client(a, b).stream("hi")
        self.assertEqual(list(s), ["ok"])
        self.assertEqual((s.response.provider, self.clock.sleeps), ("a", [1]))


class ErrorMappingTests(unittest.TestCase):
    """Simula la jerarquía de errores compartida por los SDKs openai/anthropic."""

    def setUp(self):
        class APIError(Exception):
            def __init__(self, message="", status_code=None, headers=None):
                super().__init__(message)
                self.message = message
                self.status_code = status_code
                self.response = SimpleNamespace(headers=headers or {})

        class APIConnectionError(APIError): ...
        class APITimeoutError(APIConnectionError): ...
        class APIStatusError(APIError): ...

        self.sdk = SimpleNamespace(APIError=APIError, APIConnectionError=APIConnectionError,
                                   APITimeoutError=APITimeoutError, APIStatusError=APIStatusError)

    def m(self, exc):
        return lc.map_sdk_error(self.sdk, exc, "p")

    def test_mapping(self):
        S = self.sdk.APIStatusError
        self.assertIsInstance(self.m(self.sdk.APITimeoutError("t")), lc.LLMTimeoutError)
        self.assertIsInstance(self.m(self.sdk.APIConnectionError("net")), lc.ProviderUnavailableError)
        self.assertIsInstance(self.m(S("x", 401)), lc.AuthError)
        self.assertIsInstance(self.m(S("x", 404)), lc.BadRequestError)
        self.assertIsInstance(self.m(S("x", 529)), lc.ProviderUnavailableError)
        e = self.m(S("x", 429, {"retry-after": "7"}))
        self.assertIsInstance(e, lc.RateLimitError)
        self.assertEqual(e.retry_after_s, 7.0)


class UsageMappingTests(unittest.TestCase):
    """Traducción del `usage` de cada SDK a Usage (con objetos falsos, sin SDK)."""

    def test_openai_separates_cached_tokens(self):
        from llm.client.openai_provider import usage_from_openai
        u = SimpleNamespace(prompt_tokens=1200, completion_tokens=300,
                            prompt_tokens_details=SimpleNamespace(cached_tokens=1000),
                            completion_tokens_details=SimpleNamespace(reasoning_tokens=120))
        self.assertEqual(usage_from_openai(u), lc.Usage(200, 300, cache_read_tokens=1000, reasoning_tokens=120))

    def test_openai_without_details(self):
        from llm.client.openai_provider import usage_from_openai
        u = SimpleNamespace(prompt_tokens=50, completion_tokens=5)
        self.assertEqual(usage_from_openai(u), lc.Usage(50, 5))

    def test_anthropic_cache_fields(self):
        from llm.client.anthropic_provider import usage_from_anthropic
        u = SimpleNamespace(input_tokens=200, output_tokens=300,
                            cache_read_input_tokens=1000, cache_creation_input_tokens=None)
        self.assertEqual(usage_from_anthropic(u), lc.Usage(200, 300, cache_read_tokens=1000))


class FakeStream:
    """Imita el Stream del SDK: iterable y context manager."""

    def __init__(self, items):
        self.items, self.closed = items, False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True

    def __iter__(self):
        for item in self.items:
            if isinstance(item, Exception):
                raise item
            yield item


def chunk(content=None, finish=None, usage=None, refusal=None, empty=False):
    delta = SimpleNamespace(content=content, refusal=refusal)
    choices = [] if empty else [SimpleNamespace(delta=delta, finish_reason=finish)]
    return SimpleNamespace(id="resp_s", model="gpt-x", choices=choices, usage=usage)


class OpenAIStreamTests(unittest.TestCase):
    def provider(self, result):
        from llm.client.openai_provider import OpenAIProvider
        p = OpenAIProvider("openai", "gpt-x", api_key="k")
        self.calls = []

        def create(**kwargs):
            self.calls.append(kwargs)
            return result

        p._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        p._sdk = SimpleNamespace(APIError=type("APIError", (Exception,), {}))
        return p

    def consume(self, p):
        return list(p.stream("hola", system=None, max_tokens=10, temperature=None))

    def test_stream_yields_chunks_and_reads_usage(self):
        u = SimpleNamespace(prompt_tokens=10, completion_tokens=2)
        s = FakeStream([chunk("Ho"), chunk("la"), chunk(finish="stop"), chunk(empty=True, usage=u)])
        out = self.consume(self.provider(s))
        self.assertEqual([c.text for c in out[:-1]], ["Ho", "la"])
        r = out[-1].completion
        self.assertEqual((r.text, r.stop_reason, r.model, r.id), ("Hola", "stop", "gpt-x", "resp_s"))
        self.assertEqual(r.usage, lc.Usage(10, 2))
        self.assertTrue(s.closed)
        self.assertIs(self.calls[0]["stream"], True)
        self.assertEqual(self.calls[0]["stream_options"], {"include_usage": True})

    def test_complete_does_not_stream(self):
        message = SimpleNamespace(content="hola", refusal=None)
        resp = SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")],
                               usage=None, model="gpt-x", id="r")
        p = self.provider(resp)
        self.assertEqual(p.complete("hola", system=None, max_tokens=10, temperature=None).text, "hola")
        self.assertNotIn("stream", self.calls[0])
        self.assertNotIn("stream_options", self.calls[0])
        self.assertEqual(self.calls[0]["response_format"], {"type": "json_object"})

    def test_stream_does_not_request_json(self):
        u = SimpleNamespace(prompt_tokens=1, completion_tokens=1)
        p = self.provider(FakeStream([chunk("x"), chunk(finish="stop"), chunk(empty=True, usage=u)]))
        self.consume(p)
        self.assertNotIn("response_format", self.calls[0])

    def test_stream_refusal(self):
        with self.assertRaises(lc.RefusalError):
            self.consume(self.provider(FakeStream([chunk(refusal="no"), chunk(finish="stop")])))

    def test_stream_cut_is_retryable(self):
        transport_error = lc.http_errors()[1][0]
        s = FakeStream([chunk("Ho"), transport_error("cortado")])
        with self.assertRaises(lc.ProviderUnavailableError):
            self.consume(self.provider(s))
        self.assertTrue(s.closed)

    def test_stream_without_finish_is_retryable(self):
        with self.assertRaises(lc.ProviderUnavailableError):
            self.consume(self.provider(FakeStream([chunk("Ho")])))


class ClientStreamTests(unittest.TestCase):
    def test_yields_fragments_and_final_response(self):
        c = make_client(FakeProvider("a", script=[["Ho", "la"]]))
        s = c.stream("hi")
        self.assertEqual(list(s), ["Ho", "la"])
        self.assertEqual((s.text, s.response.text, s.response.provider), ("Hola", "Hola", "a"))
        self.assertAlmostEqual(c.spent_usd, s.response.cost_usd)

    def test_retries_before_first_fragment(self):
        a = FakeProvider("a", script=[lc.ProviderUnavailableError("503"), ["ok"]])
        s = make_client(a).stream("hi")
        self.assertEqual(list(s), ["ok"])
        self.assertEqual((s.response.attempts, a.calls), (2, 2))

    def test_falls_back_before_first_fragment(self):
        a = FakeProvider("a", script=[lc.AuthError("x")])
        b = FakeProvider("b", script=[["desde b"]])
        s = make_client(a, b).stream("hi")
        self.assertEqual(list(s), ["desde b"])
        self.assertEqual(s.response.provider, "b")

    def test_no_fallback_after_first_fragment(self):
        a = FakeProvider("a", script=[["Ho", lc.ProviderUnavailableError("corte")]])
        b = FakeProvider("b", script=[["no debe usarse"]])
        c = make_client(a, b)
        s = c.stream("hi")
        with self.assertRaises(lc.ProviderUnavailableError):
            list(s)
        self.assertEqual((s.text, s.response, a.calls, b.calls), ("Ho", None, 1, 0))
        self.assertGreater(c.spent_usd, 0)

    def test_breaking_the_loop_charges_an_estimate(self):
        a = FakeProvider("a", script=[["Ho", "la"]])
        c = make_client(a)
        s = c.stream("hi")
        for _ in s:
            break
        self.assertEqual(s.text, "Ho")
        self.assertIsNone(s.response)
        self.assertGreater(c.spent_usd, 0)
        self.assertEqual(c.summary()["providers"]["a"]["errors"], 1)
        self.assertAlmostEqual(c.summary()["providers"]["a"]["cost_usd"], c.spent_usd)

    def test_budget_blocks_stream(self):
        a = FakeProvider("a", model="pricey", script=[["x"]])
        b = FakeProvider("b", model="pricey", script=[["x"]])
        with self.assertRaises(lc.BudgetExceededError):
            list(make_client(a, b, max_cost_per_request_usd=0.0001).stream("hi", max_tokens=100))
        self.assertEqual((a.calls, b.calls), (0, 0))

    def test_unknown_provider_fails_immediately(self):
        with self.assertRaises(lc.ConfigError):
            make_client(FakeProvider("a")).stream("hi", provider="otro")


class AnthropicBillingTests(unittest.TestCase):
    @staticmethod
    def entry(kind, model, i, o):
        return SimpleNamespace(type=kind, model=model, input_tokens=i, output_tokens=o,
                               cache_read_input_tokens=0, cache_creation_input_tokens=0)

    def message(self, iterations, categories):
        blocks = [SimpleNamespace(type="fallback", trigger=SimpleNamespace(category=c)) for c in categories]
        return SimpleNamespace(model="final", content=blocks,
                               usage=SimpleNamespace(iterations=iterations))

    def test_without_fallback_uses_normal_usage(self):
        from llm.client.anthropic_provider import billed_from_anthropic
        m = self.message([self.entry("message", "a", 10, 5)], [])
        self.assertIsNone(billed_from_anthropic(m))

    def test_unbilled_pre_output_refusal_is_skipped(self):
        from llm.client.anthropic_provider import billed_from_anthropic
        m = self.message([self.entry("message", "a", 500, 0),
                          self.entry("fallback_message", "b", 400, 20)], ["cyber"])
        self.assertEqual(billed_from_anthropic(m), [("b", lc.Usage(400, 20))])

    def test_billed_refusals_are_counted(self):
        from llm.client.anthropic_provider import billed_from_anthropic
        pre = self.message([self.entry("message", "a", 500, 0),
                            self.entry("fallback_message", "b", 400, 20)], ["bio"])
        mid = self.message([self.entry("message", "a", 500, 30),
                            self.entry("fallback_message", "b", 400, 20)], ["cyber"])
        expected = [("a", lc.Usage(500, 0)), ("b", lc.Usage(400, 20))]
        self.assertEqual(billed_from_anthropic(pre), expected)
        self.assertEqual(billed_from_anthropic(mid)[0], ("a", lc.Usage(500, 30)))

    def test_client_prices_each_model(self):
        raw = lc.RawCompletion('{"a": 1}', lc.Usage(1, 1), "end_turn", model="cheap",
                               billed=[("pricey", lc.Usage(1000, 0)), ("cheap", lc.Usage(1000, 0))])
        r = make_client(FakeProvider("a", script=[raw])).complete("hi")
        self.assertAlmostEqual(r.cost_usd, (1000 * 100 + 1000 * 1) / 1e6)


class SettingsTests(unittest.TestCase):

    """LLMClient.from_settings: recibe un dict, no lee archivos."""

    def test_defaults(self):
        c = lc.LLMClient.from_settings({})
        self.assertEqual([p.name for p in c.providers], ["anthropic", "openai"])
        self.assertIsInstance(c.providers[0], AnthropicProvider)
        self.assertIsNone(c.budget_usd)

    def test_reads_values(self):
        c = lc.LLMClient.from_settings({
            "LLM_PRIMARY_PROVIDER": "openai",
            "LLM_SECONDARY_PROVIDER": "anthropic",
            "LLM_BUDGET_USD": "1.5",
            "OPENAI_API_KEY": "sk-test",
            "OPENAI_MODEL": "gpt-x",
            "OPENAI_PRICE_INPUT": "1", "OPENAI_PRICE_OUTPUT": "2",
            "ANTHROPIC_SERVER_FALLBACKS": "false",
            "ANTHROPIC_EFFORT": "low",
        })
        openai_p, anth_p = c.providers
        self.assertEqual(openai_p.name, "openai")
        self.assertEqual(openai_p.api_key, "sk-test")
        self.assertEqual(openai_p.model, "gpt-x")
        self.assertEqual(c.pricing["gpt-x"], lc.Price(1.0, 2.0))
        self.assertEqual(c.budget_usd, 1.5)
        self.assertEqual(anth_p.options, {"server_fallbacks": False, "effort": "low"})

    def test_unknown_model_without_price_fails(self):
        with self.assertRaises(lc.ConfigError):
            lc.LLMClient.from_settings({"LLM_PRIMARY_PROVIDER": "openai",
                                        "LLM_SECONDARY_PROVIDER": "anthropic",
                                        "OPENAI_MODEL": "otro"})

    def test_reads_optional_provider(self):
        c = lc.LLMClient.from_settings({
            "LLM_OPTIONAL_PROVIDER": "claude_rapido",
            "CLAUDE_RAPIDO_TYPE": "anthropic",
            "CLAUDE_RAPIDO_MODEL": "claude-haiku-5-5",
        })
        self.assertEqual([p.name for p in c.providers], ["anthropic", "openai", "claude_rapido"])
        self.assertEqual(c.optional.name, "claude_rapido")

    def test_bad_number_fails(self):
        with self.assertRaises(lc.ConfigError):
            lc.LLMClient.from_settings({"LLM_BUDGET_USD": "mucho"})


class LoadEnvFileTests(unittest.TestCase):
    """config.load_env_file: parser del .env, independiente del cliente."""

    def test_parses_file(self):
        import tempfile
        path = Path(tempfile.mkdtemp()) / ".env"
        path.write_text(
            "# comentario\n"
            "\n"
            "export LLM_BUDGET_USD=1.5\n"
            'OPENAI_API_KEY="sk-archivo"\n'
            "OPENAI_MODEL=gpt-x  # modelo nuevo\n"
            "VACIA=\n"
            "VACIA_COMENTADA=      # sin valor\n"
            "CON_TAB=x\t# comentario\n"
            "NUMERAL=a#b\n",
            encoding="utf-8",
        )
        self.assertEqual(load_env_file(path), {
            "LLM_BUDGET_USD": "1.5",
            "OPENAI_API_KEY": "sk-archivo",
            "OPENAI_MODEL": "gpt-x",
            "VACIA": "",
            "VACIA_COMENTADA": "",
            "CON_TAB": "x",
            "NUMERAL": "a#b",
        })

    def test_missing_file_is_empty(self):
        self.assertEqual(load_env_file("/no/existe/.env"), {})

    def test_example_file_builds_a_client(self):
        example = Path(__file__).resolve().parents[1] / "src" / "config" / ".env.example"
        c = lc.LLMClient.from_settings(load_env_file(example))
        self.assertEqual(len(c.providers), 2)


class BackoffTests(unittest.TestCase):
    """Espera exponencial con jitter: delay = base * 2 ** (intento - 1), con techo."""

    def test_upper_bound_doubles_until_max(self):
        c = make_client(FakeProvider("a"))
        with mock.patch("llm.client.client.random.uniform", lambda low, high: high):
            delays = [c._jittered_delay(n) for n in range(1, 7)]
        self.assertEqual(delays, [0.5, 1, 2, 4, 8, 8])

    def test_lower_bound_is_half(self):
        c = make_client(FakeProvider("a"))
        with mock.patch("llm.client.client.random.uniform", lambda low, high: low):
            delays = [c._jittered_delay(n) for n in range(1, 7)]
        self.assertEqual(delays, [0.25, 0.5, 1, 2, 4, 4])

    def test_jitter_range_is_half_delay_to_delay(self):
        c = make_client(FakeProvider("a"))
        with mock.patch("llm.client.client.random.uniform", return_value=3.0) as uniform:
            self.assertEqual(c._jittered_delay(4), 3.0)
        uniform.assert_called_once_with(2.0, 4.0)

    def test_random_values_stay_in_range(self):
        c = make_client(FakeProvider("a"))
        for _ in range(1000):
            self.assertTrue(2 <= c._jittered_delay(4) <= 4)

    def test_values_are_not_all_equal(self):
        c = make_client(FakeProvider("a"))
        self.assertGreater(len({c._jittered_delay(4) for _ in range(50)}), 1)

    def test_huge_attempt_does_not_overflow(self):
        c = make_client(FakeProvider("a"))
        self.assertTrue(4 <= c._jittered_delay(100_000) <= 8)

    def test_uses_configured_base_and_max(self):
        c = make_client(FakeProvider("a"), backoff_base_s=1, backoff_max_s=3)
        with mock.patch("llm.client.client.random.uniform", lambda low, high: high):
            self.assertEqual([c._jittered_delay(n) for n in range(1, 5)], [1, 2, 3, 3])

    def test_transient_error_respects_retry_after_up_to_max(self):
        c = make_client(FakeProvider("a"))
        self.assertEqual(c._backoff(1, lc.ProviderUnavailableError("503", retry_after_s=3)), 3)
        self.assertEqual(c._backoff(1, lc.ProviderUnavailableError("503", retry_after_s=30)), 8)

    def test_rate_limit_backoff_restarts_after_success(self):
        clock = ManualClock()
        a = FakeProvider("a", script=[rate_limited(), ok(), rate_limited(), ok()])
        c = make_client(a, clock=clock, sleep=clock.sleep)
        with mock.patch("llm.client.client.random.uniform", lambda low, high: high):
            c.complete("hi", provider="a")
            c.complete("hi", provider="a")
        self.assertEqual(clock.sleeps, [0.5, 0.5])


class AttemptsTests(unittest.TestCase):
    """range(1, max_retries + 2): la llamada original más los reintentos."""

    def test_total_calls_are_retries_plus_one(self):
        for retries in (0, 1, 2, 3):
            with self.subTest(max_retries=retries):
                sleeps = []
                a = FakeProvider("a", script=[lc.ProviderUnavailableError("503")] * (retries + 1))
                b = FakeProvider("b", script=[ok()])
                c = make_client(a, b, max_retries=retries, sleep=sleeps.append,
                                circuit_failure_threshold=10)
                self.assertEqual(c.complete("hi").provider, "b")
                self.assertEqual(a.calls, retries + 1)
                self.assertEqual(len(sleeps), retries)  # no espera después del último intento
                failed = [r.attempt for r in c.records if r.provider == "a"]
                self.assertEqual(failed, list(range(1, retries + 2)))

    def test_stops_at_first_success(self):
        a = FakeProvider("a", script=[lc.ProviderUnavailableError("503"), ok(), ok()])
        r = make_client(a, max_retries=5).complete("hi")
        self.assertEqual((r.attempts, a.calls, len(a.script)), (2, 2, 1))

    def test_stream_total_calls_are_retries_plus_one(self):
        a = FakeProvider("a", script=[lc.ProviderUnavailableError("503")] * 3)
        b = FakeProvider("b", script=[["ok"]])
        s = make_client(a, b, max_retries=2).stream("hi")
        self.assertEqual(list(s), ["ok"])
        self.assertEqual((a.calls, s.response.provider), (3, "b"))


class TimedProvider(FakeProvider):
    """Proveedor falso que hace avanzar el reloj como si la llamada tardara."""

    def __init__(self, name, clock, seconds, script=()):
        super().__init__(name, script=script)
        self.clock, self.seconds = clock, seconds

    def complete(self, prompt, *, system, max_tokens, temperature):
        self.clock.now += self.seconds
        return super().complete(prompt, system=system, max_tokens=max_tokens, temperature=temperature)

    def stream(self, prompt, *, system, max_tokens, temperature):
        self.clock.now += self.seconds
        yield from super().stream(prompt, system=system, max_tokens=max_tokens, temperature=temperature)


class LatencyTests(unittest.TestCase):
    def setUp(self):
        self.clock = ManualClock()

    def client(self, a, b=None, **kw):
        return make_client(a, b, clock=self.clock, sleep=self.clock.sleep, **kw)

    def test_latency_is_in_milliseconds(self):
        a = TimedProvider("a", self.clock, 1.85, [ok()])
        self.assertAlmostEqual(self.client(a).complete("hi").latency_ms, 1850)

    def test_latency_excludes_backoff_wait(self):
        a = TimedProvider("a", self.clock, 1, [lc.ProviderUnavailableError("503", retry_after_s=5), ok()])
        r = self.client(a).complete("hi")
        self.assertEqual(self.clock.sleeps, [5])
        self.assertAlmostEqual(r.latency_ms, 1000)

    def test_failed_call_records_latency(self):
        a = TimedProvider("a", self.clock, 0.25, [lc.AuthError("x")])
        c = self.client(a, FakeProvider("b", script=[ok()]))
        c.complete("hi")
        self.assertAlmostEqual(c.records[0].latency_ms, 250)
        self.assertFalse(c.records[0].ok)

    def test_stream_measures_latency(self):
        a = TimedProvider("a", self.clock, 2, [["Ho", "la"]])
        s = self.client(a).stream("hi")
        list(s)
        self.assertAlmostEqual(s.response.latency_ms, 2000)

    def test_summary_latency_avg_and_p95(self):
        a = TimedProvider("a", self.clock, 1, [ok(), ok()])
        c = self.client(a)
        c.complete("hi")
        a.seconds = 3
        c.complete("hi")
        stats = c.summary()["providers"]["a"]
        self.assertEqual((stats["latency_ms_avg"], stats["latency_ms_p95"]), (2000, 3000))

    def test_summary_without_successes_has_no_latency(self):
        a = TimedProvider("a", self.clock, 1, [lc.AuthError("x")])
        b = FakeProvider("b", script=[ok()])
        c = self.client(a, b)
        c.complete("hi")
        self.assertIsNone(c.summary()["providers"]["a"]["latency_ms_avg"])

    def test_slow_call_logs_warning(self):
        a = TimedProvider("a", self.clock, 2, [ok()])
        with self.assertLogs("llm", level="WARNING") as logs:
            self.client(a, slow_call_ms=1000).complete("hi")
        self.assertIn("slow call", logs.output[0])

    def test_fast_call_does_not_warn(self):
        a = TimedProvider("a", self.clock, 0.5, [ok()])
        with self.assertNoLogs("llm", level="WARNING"):
            self.client(a, slow_call_ms=1000).complete("hi")


class LLMStreamTests(unittest.TestCase):
    def test_no_call_until_iterated(self):
        a = FakeProvider("a", script=[["hola"]])
        s = make_client(a).stream("hi")
        self.assertEqual(a.calls, 0)
        s.close()
        self.assertEqual((list(s), a.calls), ([], 0))

    def test_second_iteration_is_empty_and_keeps_response(self):
        s = make_client(FakeProvider("a", script=[["Ho", "la"]])).stream("hi")
        list(s)
        response = s.response
        self.assertEqual(list(s), [])
        self.assertIs(s.response, response)
        self.assertEqual(s.text, "Hola")

    def test_text_grows_while_iterating(self):
        s = make_client(FakeProvider("a", script=[["Ho", "la"]])).stream("hi")
        seen = [s.text for _ in s]
        self.assertEqual(seen, ["Ho", "Hola"])

    def test_response_is_none_until_finished(self):
        s = make_client(FakeProvider("a", script=[["Ho", "la"]])).stream("hi")
        for _ in s:
            self.assertIsNone(s.response)
        self.assertIsNotNone(s.response)

    def test_closing_stops_provider_generator(self):
        closed = []

        class Closable(FakeProvider):
            def stream(self, prompt, *, system, max_tokens, temperature):
                try:
                    yield lc.StreamChunk(text="Ho")
                    yield lc.StreamChunk(text="la")
                finally:
                    closed.append(True)

        s = make_client(Closable("a")).stream("hi")
        for _ in s:
            break
        self.assertEqual(closed, [True])

    def test_provider_without_final_completion_is_retried(self):
        class NoFinal(FakeProvider):
            def stream(self, prompt, *, system, max_tokens, temperature):
                self.calls += 1
                return
                yield

        a = NoFinal("a")
        s = make_client(a, FakeProvider("b", script=[["ok"]])).stream("hi")
        self.assertEqual(list(s), ["ok"])
        self.assertEqual((a.calls, s.response.provider), (3, "b"))

    def test_partial_cost_estimate(self):
        c = make_client(FakeProvider("a", script=[["Ho", lc.ProviderUnavailableError("corte")]]))
        with self.assertRaises(lc.ProviderUnavailableError):
            list(c.stream("hola"))
        # entrada: 4 // 3 + 1 = 2 tokens; salida: 2 // 3 + 1 = 1 token
        self.assertAlmostEqual(c.spent_usd, (2 * 1 + 1 * 2) / 1e6)

    def test_stream_all_fail(self):
        c = make_client(FakeProvider("a", script=[lc.AuthError("x")]),
                        FakeProvider("b", script=[lc.BadRequestError("y")]))
        with self.assertRaises(lc.AllProvidersFailedError) as cm:
            list(c.stream("hi"))
        self.assertEqual(len(cm.exception.errors), 2)


def fake_sdk():
    """Misma jerarquía de errores que los SDKs openai/anthropic."""

    class APIError(Exception):
        def __init__(self, message="", status_code=None, headers=None):
            super().__init__(message)
            self.message = message
            self.status_code = status_code
            self.response = SimpleNamespace(headers=headers or {})

    class APIConnectionError(APIError): ...
    class APITimeoutError(APIConnectionError): ...
    class APIStatusError(APIError): ...

    return SimpleNamespace(APIError=APIError, APIConnectionError=APIConnectionError,
                           APITimeoutError=APITimeoutError, APIStatusError=APIStatusError)


class ExtraErrorMappingTests(unittest.TestCase):
    def setUp(self):
        self.sdk = fake_sdk()

    def test_bare_error_code_gets_the_body_message(self):
        """Gemini manda el error como lista: el SDK solo deja "Error code: 404"."""
        exc = self.sdk.APIStatusError("Error code: 404", 404)
        exc.response = SimpleNamespace(headers={}, text='[{"error": {"code": 404, "message": '
                                                         '"This model models/x is no longer available"}}]')
        e = lc.map_sdk_error(self.sdk, exc, "gemini")
        self.assertIn("no longer available", str(e))
        self.assertEqual(e.status_code, 404)

    def test_408_is_timeout(self):
        e = lc.map_sdk_error(self.sdk, self.sdk.APIStatusError("x", 408), "p")
        self.assertIsInstance(e, lc.LLMTimeoutError)

    def test_unknown_sdk_error_is_generic(self):
        e = lc.map_sdk_error(self.sdk, self.sdk.APIError("raro"), "p")
        self.assertIs(type(e), lc.LLMError)
        self.assertFalse(e.retryable)

    def test_retry_after_not_numeric_is_ignored(self):
        e = lc.map_sdk_error(self.sdk, self.sdk.APIStatusError(
            "x", 429, {"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}), "p")
        self.assertIsInstance(e, lc.RateLimitError)
        self.assertIsNone(e.retry_after_s)

    def test_retry_after_too_long_is_a_rate_limit_error(self):
        e = lc.RetryAfterTooLongError("x", retry_after_s=30)
        self.assertIsInstance(e, lc.RateLimitError)
        self.assertFalse(e.retryable)

    def test_error_text_includes_provider_and_status(self):
        self.assertEqual(str(lc.AuthError("mal", provider="p", status_code=401)),
                         "[p] AuthError (HTTP 401): mal")


class FakeAnthropicStream:
    def __init__(self, texts, final, error=None):
        self.texts, self.final, self.error, self.closed = texts, final, error, False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True

    @property
    def text_stream(self):
        yield from self.texts
        if self.error:
            raise self.error

    def get_final_message(self):
        return self.final


def anthropic_message(text="Hola", stop="end_turn", iterations=None, blocks=()):
    usage = SimpleNamespace(input_tokens=10, output_tokens=2, cache_read_input_tokens=0,
                            cache_creation_input_tokens=0, iterations=iterations)
    return SimpleNamespace(id="msg_1", model="claude-opus-5-5", stop_reason=stop, stop_details=None,
                           content=[*blocks, SimpleNamespace(type="text", text=text)], usage=usage)


class AnthropicProviderTests(unittest.TestCase):
    """Proveedor Anthropic con un cliente falso: no necesita el SDK."""

    ARGS = {"system": None, "max_tokens": 10, "temperature": None}

    def provider(self, result, **options):
        p = AnthropicProvider("anthropic", "claude-opus-5-5", api_key="k", **options)
        self.normal, self.beta = [], []

        def api(calls):
            def call(**kwargs):
                calls.append(kwargs)
                if isinstance(result, Exception):
                    raise result
                return result
            return SimpleNamespace(create=call, stream=call)

        p._client = SimpleNamespace(messages=api(self.normal),
                                    beta=SimpleNamespace(messages=api(self.beta)))
        p._sdk = self.sdk
        return p

    def setUp(self):
        self.sdk = fake_sdk()

    def test_complete_sends_expected_request(self):
        p = self.provider(anthropic_message(), effort="low")
        r = p.complete("hola", system="sé breve", max_tokens=10, temperature=0.7)
        self.assertEqual((r.text, r.stop_reason, r.id), ("Hola", "end_turn", "msg_1"))
        self.assertEqual(self.normal[0], {
            "model": "claude-opus-5-5", "max_tokens": 10, "system": "sé breve",
            "messages": [{"role": "user", "content": "hola"}],
            "output_config": {"effort": "low"},
        })
        self.assertEqual(self.beta, [])

    def test_complete_with_server_fallbacks_uses_beta(self):
        p = self.provider(anthropic_message(), server_fallbacks=True)
        p.complete("hola", **self.ARGS)
        self.assertEqual(self.normal, [])
        self.assertEqual(self.beta[0]["betas"], [AnthropicProvider.FALLBACK_BETA])
        self.assertEqual(self.beta[0]["extra_body"], {"fallbacks": "default"})

    def test_complete_refusal(self):
        with self.assertRaises(lc.RefusalError):
            self.provider(anthropic_message(stop="refusal")).complete("hola", **self.ARGS)

    def refusal_provider(self, *results, **options):
        """Proveedor que devuelve `results` en orden; registra cada llamada (normal o beta)."""
        p = AnthropicProvider("anthropic", "claude-opus-5-5", api_key="k",
                              refusal_fallback_model="claude-sonnet-5-5", **options)
        queue, self.calls = list(results), []

        def api(kind):
            def call(**kwargs):
                self.calls.append((kind, kwargs["model"]))
                return queue.pop(0)
            return SimpleNamespace(create=call)

        p._client = SimpleNamespace(messages=api("normal"), beta=SimpleNamespace(messages=api("beta")))
        p._sdk = self.sdk
        return p

    @staticmethod
    def refused(output_tokens=0, category=None):
        m = anthropic_message("", stop="refusal")
        m.usage.output_tokens = output_tokens
        m.stop_details = SimpleNamespace(category=category)
        return m

    def test_refusal_fallback_uses_the_standard_api(self):
        ok_msg = anthropic_message('{"a": 1}')
        ok_msg.model = "claude-sonnet-5-5"
        # Con el fallback del servidor prendido: primero la beta y, si rechaza, la API normal.
        p = self.refusal_provider(self.refused(category="cyber"), ok_msg, server_fallbacks=True)
        r = p.complete("hola", **self.ARGS)
        self.assertEqual(self.calls, [("beta", "claude-opus-5-5"), ("normal", "claude-sonnet-5-5")])
        self.assertEqual((r.text, r.model), ('{"a": 1}', "claude-sonnet-5-5"))
        self.assertIn("claude-opus-5-5 refused the request", r.fallback_reason)
        # Un rechazo antes de generar texto (categoría no facturada) no se cobra.
        self.assertEqual(r.billed, [("claude-sonnet-5-5", lc.Usage(10, 2))])

    def test_refusal_fallback_bills_a_refusal_with_output(self):
        ok_msg = anthropic_message('{"a": 1}')
        ok_msg.model = "claude-sonnet-5-5"
        r = self.refusal_provider(self.refused(output_tokens=5), ok_msg).complete("hola", **self.ARGS)
        self.assertEqual([m for m, _ in r.billed], ["claude-opus-5-5", "claude-sonnet-5-5"])

    def test_refusal_fallback_that_also_refuses(self):
        p = self.refusal_provider(self.refused(), self.refused())
        with self.assertRaises(lc.RefusalError):
            p.complete("hola", **self.ARGS)
        self.assertEqual(len(self.calls), 2)

    def test_no_refusal_no_fallback_call(self):
        r = self.refusal_provider(anthropic_message()).complete("hola", **self.ARGS)
        self.assertEqual((self.calls, r.fallback_reason), ([("normal", "claude-opus-5-5")], None))

    def test_client_reports_model_change_after_refusal(self):
        ok_msg = anthropic_message('{"a": 1}')
        ok_msg.model = "claude-sonnet-5-5"
        rows = []
        p = self.refusal_provider(self.refused(), ok_msg)
        c = lc.LLMClient(p, FakeProvider("relleno"), dict(lc.DEFAULT_PRICING, cheap=lc.Price(1, 2)),
                         metrics=rows.append, sleep=lambda s: None)
        with self.assertLogs("llm", "WARNING") as logs:
            r = c.complete("hola")
        self.assertEqual((r.provider, r.model), ("anthropic", "claude-sonnet-5-5"))
        row = rows[0]
        self.assertEqual((row["fallback"], row["fallback_from"], row["fallback_to"]),
                         (True, "anthropic:claude-opus-5-5", "anthropic:claude-sonnet-5-5"))
        self.assertIn("refused the request", row["fallback_reason"])
        self.assertTrue(any("fallback triggered: model changed from anthropic:claude-opus-5-5 to "
                            "anthropic:claude-sonnet-5-5" in line for line in logs.output))

    def test_refusal_fallback_model_needs_price_and_must_differ(self):
        p = AnthropicProvider("anthropic", "claude-opus-5-5", refusal_fallback_model="sin-precio")
        with self.assertRaisesRegex(lc.ConfigError, "sin-precio"):
            lc.LLMClient(p, FakeProvider("relleno"), dict(lc.DEFAULT_PRICING, cheap=lc.Price(1, 2)))
        with self.assertRaisesRegex(lc.ConfigError, "distinto"):
            lc.LLMClient.from_settings({"LLM_PRIMARY_PROVIDER": "anthropic", "LLM_SECONDARY_PROVIDER": "openai",
                                        "ANTHROPIC_MODEL": "claude-opus-5-5",
                                        "ANTHROPIC_REFUSAL_FALLBACK_MODEL": "claude-opus-5-5"})

    def test_complete_maps_api_errors(self):
        p = self.provider(self.sdk.APIStatusError("x", 401))
        with self.assertRaises(lc.AuthError):
            p.complete("hola", **self.ARGS)

    def test_stream_yields_fragments_and_final(self):
        s = FakeAnthropicStream(["Ho", "la"], anthropic_message())
        out = list(self.provider(s).stream("hola", **self.ARGS))
        self.assertEqual([c.text for c in out[:-1]], ["Ho", "la"])
        self.assertEqual(out[-1].completion.text, "Hola")
        self.assertEqual(out[-1].completion.usage, lc.Usage(10, 2))
        self.assertTrue(s.closed)

    def test_stream_with_server_fallbacks_uses_beta(self):
        s = FakeAnthropicStream(["Hola"], anthropic_message())
        list(self.provider(s, server_fallbacks=True).stream("hola", **self.ARGS))
        self.assertEqual((len(self.normal), len(self.beta)), (0, 1))

    def test_stream_closed_without_stop_reason_fails(self):
        s = FakeAnthropicStream(["Ho"], anthropic_message("Ho", stop=None))
        with self.assertRaises(lc.ProviderUnavailableError):
            list(self.provider(s).stream("hola", **self.ARGS))

    def test_stream_refusal(self):
        s = FakeAnthropicStream(["Ho"], anthropic_message("Ho", stop="refusal"))
        with self.assertRaises(lc.RefusalError):
            list(self.provider(s).stream("hola", **self.ARGS))

    def test_stream_network_cut(self):
        s = FakeAnthropicStream(["Ho"], None, lc.http_errors()[1][0]("cortado"))
        with self.assertRaises(lc.ProviderUnavailableError):
            list(self.provider(s).stream("hola", **self.ARGS))
        self.assertTrue(s.closed)

    def test_stream_timeout(self):
        s = FakeAnthropicStream(["Ho"], None, lc.http_errors()[0][0]("lento"))
        with self.assertRaises(lc.LLMTimeoutError):
            list(self.provider(s).stream("hola", **self.ARGS))

    def test_stream_maps_rate_limit_with_retry_after(self):
        p = self.provider(self.sdk.APIStatusError("x", 429, {"retry-after": "7"}))
        with self.assertRaises(lc.RateLimitError) as cm:
            list(p.stream("hola", **self.ARGS))
        self.assertEqual(cm.exception.retry_after_s, 7.0)

    def test_completion_includes_billed_iterations(self):
        entry = lambda kind, model, i, o: SimpleNamespace(  # noqa: E731
            type=kind, model=model, input_tokens=i, output_tokens=o,
            cache_read_input_tokens=0, cache_creation_input_tokens=0)
        block = SimpleNamespace(type="fallback", trigger=SimpleNamespace(category="bio"))
        message = anthropic_message(iterations=[entry("message", "m1", 5, 0),
                                                entry("fallback_message", "m2", 7, 3)], blocks=[block])
        r = self.provider(message).complete("hola", **self.ARGS)
        self.assertEqual(r.billed, [("m1", lc.Usage(5, 0)), ("m2", lc.Usage(7, 3))])

    def test_missing_sdk_is_config_error(self):
        p = AnthropicProvider("anthropic", "claude-opus-5-5", api_key="k")
        with mock.patch.dict(sys.modules, {"anthropic": None}):
            with self.assertRaises(lc.ConfigError):
                p.complete("hola", **self.ARGS)


class OpenAIProviderTests(unittest.TestCase):
    ARGS = {"system": None, "max_tokens": 10, "temperature": None}

    def setUp(self):
        self.sdk = fake_sdk()

    def provider(self, result):
        from llm.client.openai_provider import OpenAIProvider
        p = OpenAIProvider("openai", "gpt-x", api_key="k")
        self.calls = []

        def create(**kwargs):
            self.calls.append(kwargs)
            if isinstance(result, Exception):
                raise result
            return result

        p._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        p._sdk = self.sdk
        return p

    @staticmethod
    def response(content="hola", refusal=None):
        message = SimpleNamespace(content=content, refusal=refusal)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")],
                               usage=None, model="gpt-x", id="r")

    def test_sends_system_as_message_and_temperature(self):
        self.provider(self.response()).complete("hola", system="sé breve", max_tokens=10, temperature=0.2)
        self.assertEqual(self.calls[0]["messages"], [{"role": "system", "content": "sé breve"},
                                                     {"role": "user", "content": "hola"}])
        self.assertEqual(self.calls[0]["temperature"], 0.2)

    def test_without_system_sends_only_user(self):
        self.provider(self.response()).complete("hola", **self.ARGS)
        self.assertEqual(self.calls[0]["messages"], [{"role": "user", "content": "hola"}])
        self.assertNotIn("temperature", self.calls[0])

    def test_complete_refusal(self):
        with self.assertRaises(lc.RefusalError):
            self.provider(self.response(None, "no")).complete("hola", **self.ARGS)

    def test_complete_maps_api_errors(self):
        with self.assertRaises(lc.RateLimitError):
            self.provider(self.sdk.APIStatusError("x", 429)).complete("hola", **self.ARGS)

    def test_stream_maps_api_errors(self):
        with self.assertRaises(lc.AuthError):
            list(self.provider(self.sdk.APIStatusError("x", 401)).stream("hola", **self.ARGS))

    def test_stream_timeout(self):
        s = FakeStream([chunk("Ho"), lc.http_errors()[0][0]("lento")])
        with self.assertRaises(lc.LLMTimeoutError):
            list(self.provider(s).stream("hola", **self.ARGS))

    def test_stream_without_usage_warns(self):
        s = FakeStream([chunk("Ho"), chunk(finish="stop")])
        with self.assertLogs("llm", level="WARNING"):
            out = list(self.provider(s).stream("hola", **self.ARGS))
        self.assertEqual(out[-1].completion.usage, lc.Usage())

    def test_missing_sdk_is_config_error(self):
        from llm.client.openai_provider import OpenAIProvider
        p = OpenAIProvider("openai", "gpt-x", api_key="k")
        with mock.patch.dict(sys.modules, {"openai": None}):
            with self.assertRaises(lc.ConfigError):
                p.complete("hola", **self.ARGS)

    def test_missing_api_key_is_auth_error(self):
        from llm.client.openai_provider import OpenAIProvider
        p = OpenAIProvider("openai", "gpt-x")
        with mock.patch.dict(sys.modules, {"openai": SimpleNamespace()}):
            with self.assertRaises(lc.AuthError):
                p.complete("hola", **self.ARGS)


class ExtraSettingsTests(unittest.TestCase):
    def test_unknown_provider_type_fails(self):
        with self.assertRaises(lc.ConfigError):
            lc.LLMClient.from_settings({"LLM_OPTIONAL_PROVIDER": "inventado"})

    def test_custom_name_with_type_works(self):
        c = lc.LLMClient.from_settings({
            "LLM_PRIMARY_PROVIDER": "claude_rapido",
            "CLAUDE_RAPIDO_TYPE": "anthropic",
            "CLAUDE_RAPIDO_MODEL": "claude-haiku-5-5",
        })
        self.assertIsInstance(c.primary, AnthropicProvider)
        self.assertEqual(c.primary.name, "claude_rapido")

    def test_missing_model_fails(self):
        with mock.patch.dict(lc.DEFAULT_MODELS, {"openai": ""}):
            with self.assertRaises(lc.ConfigError):
                lc.LLMClient.from_settings({})

    def test_same_primary_and_secondary_fails(self):
        with self.assertRaises(lc.ConfigError):
            lc.LLMClient.from_settings({"LLM_PRIMARY_PROVIDER": "openai"})

    def test_reads_backoff_values(self):
        c = lc.LLMClient.from_settings({"LLM_MAX_RETRIES": "5", "LLM_BACKOFF_BASE_S": "1",
                                        "LLM_BACKOFF_MAX_S": "60"})
        self.assertEqual((c.max_retries, c.backoff_base_s, c.backoff_max_s), (5, 1.0, 60.0))

    def test_overrides_replace_settings(self):
        c = lc.LLMClient.from_settings({"LLM_MAX_RETRIES": "5"}, max_retries=1)
        self.assertEqual(c.max_retries, 1)


class RetryAfterParsingTests(unittest.TestCase):
    def setUp(self):
        self.sdk = fake_sdk()

    def parse(self, value):
        exc = self.sdk.APIStatusError("x", 429, {"retry-after": value})
        return lc.map_sdk_error(self.sdk, exc, "p").retry_after_s

    def test_invalid_numbers_are_ignored(self):
        for value in ("nan", "NaN", "inf", "-inf", "Infinity"):
            with self.subTest(value=value):
                self.assertIsNone(self.parse(value))

    def test_valid_numbers_are_kept(self):
        self.assertEqual((self.parse("7"), self.parse("1.5"), self.parse("0")), (7.0, 1.5, 0.0))

    def test_nan_header_uses_backoff_instead_of_crashing(self):
        clock = ManualClock()
        error = lc.map_sdk_error(self.sdk, self.sdk.APIStatusError("x", 429, {"retry-after": "nan"}), "a")
        a = FakeProvider("a", script=[error, ok()])
        c = make_client(a, clock=clock, sleep=clock.sleep)
        self.assertEqual(c.complete("hi", provider="a").provider, "a")
        self.assertTrue(0.25 <= clock.sleeps[0] <= 0.5)


def server_error(code=500):
    return lc.ProviderUnavailableError(str(code), status_code=code)


class CircuitBreakerTests(unittest.TestCase):
    def breaker(self, **kw):
        return lc.CircuitBreaker(**{"failure_threshold": 2, "open_s": 10, "half_open_successes": 2,
                                    "max_opens": 3, **kw})

    def test_starts_closed(self):
        b = self.breaker()
        self.assertEqual(b.state, lc.CIRCUIT_CLOSED)
        self.assertTrue(b.allow(0))

    def test_opens_at_threshold(self):
        b = self.breaker()
        b.record_failure(0)
        self.assertEqual(b.state, lc.CIRCUIT_CLOSED)
        b.record_failure(0)
        self.assertEqual(b.state, lc.CIRCUIT_OPEN)
        self.assertFalse(b.allow(9.9))

    def test_success_resets_consecutive_failures(self):
        b = self.breaker()
        b.record_failure(0)
        b.record_success()
        b.record_failure(0)
        self.assertEqual(b.state, lc.CIRCUIT_CLOSED)

    def test_half_open_after_wait(self):
        b = self.breaker()
        b.record_failure(0), b.record_failure(0)
        self.assertEqual(b.circuit_retry_after(4), 6)
        self.assertTrue(b.allow(10))
        self.assertEqual(b.state, lc.CIRCUIT_HALF_OPEN)

    def test_half_open_closes_after_required_successes(self):
        b = self.breaker()
        b.record_failure(0), b.record_failure(0), b.allow(10)
        b.record_success()
        self.assertEqual(b.state, lc.CIRCUIT_HALF_OPEN)
        b.record_success()
        self.assertEqual((b.state, b.opens), (lc.CIRCUIT_CLOSED, 0))

    def test_half_open_failure_reopens(self):
        b = self.breaker()
        b.record_failure(0), b.record_failure(0), b.allow(10)
        b.record_failure(10)
        self.assertEqual((b.state, b.opens, b.opened_at), (lc.CIRCUIT_OPEN, 2, 10))

    def test_max_opens_stops_testing(self):
        b = self.breaker(failure_threshold=1, max_opens=2)
        b.record_failure(0), b.allow(10), b.record_failure(10)
        self.assertTrue(b.exhausted)
        self.assertFalse(b.allow(10_000))
        self.assertIsNone(b.circuit_retry_after(10_000))
        b.reset()
        self.assertTrue(b.allow(10_000))

    def test_invalid_config(self):
        for kw in ({"failure_threshold": 0}, {"half_open_successes": 0}, {"max_opens": 0}, {"open_s": -1}):
            with self.subTest(kw), self.assertRaises(lc.ConfigError):
                self.breaker(**kw)


class ClientCircuitTests(unittest.TestCase):
    def setUp(self):
        self.clock = ManualClock()
        self.sleeps = []

    def client(self, a, b=None, **kw):
        return make_client(a, b, clock=self.clock, sleep=self.sleeps.append, **kw)

    def state(self, c, name="a"):
        return c._circuits[name].state

    def test_5xx_opens_and_uses_other_provider(self):
        a = FakeProvider("a", script=[server_error()] * 3)
        b = FakeProvider("b", script=[ok()])
        c = self.client(a, b)
        self.assertEqual(c.complete("hi").provider, "b")
        self.assertEqual((a.calls, len(self.sleeps), self.state(c)), (3, 2, lc.CIRCUIT_OPEN))

    def test_opening_stops_retries(self):
        a = FakeProvider("a", script=[server_error()] * 5)
        c = self.client(a, FakeProvider("b", script=[ok()]), max_retries=4, circuit_failure_threshold=2)
        c.complete("hi")
        self.assertEqual((a.calls, len(self.sleeps)), (2, 1))

    def test_all_5xx_codes_count(self):
        for code in (500, 502, 503, 504, 529):
            with self.subTest(code=code):
                a = FakeProvider("a", script=[server_error(code)])
                c = self.client(a, FakeProvider("b", script=[ok()]), circuit_failure_threshold=1)
                c.complete("hi")
                self.assertEqual(self.state(c), lc.CIRCUIT_OPEN)

    def test_timeouts_and_network_errors_open(self):
        sdk = fake_sdk()
        errors = (lc.LLMTimeoutError("t"), lc.ProviderUnavailableError("red"),
                  lc.map_sdk_error(sdk, sdk.APITimeoutError("t"), "a"),
                  lc.map_sdk_error(sdk, sdk.APIConnectionError("red"), "a"),
                  lc.map_sdk_error(sdk, sdk.APIStatusError("x", 408), "a"))
        for error in errors:
            with self.subTest(error=type(error).__name__):
                a = FakeProvider("a", script=[error])
                c = self.client(a, FakeProvider("b", script=[ok()]), circuit_failure_threshold=1)
                self.assertEqual(c.complete("hi").provider, "b")
                self.assertEqual((a.calls, self.state(c)), (1, lc.CIRCUIT_OPEN))

    def test_mixed_failures_add_up(self):
        a = FakeProvider("a", script=[server_error(), lc.LLMTimeoutError("t"),
                                      lc.ProviderUnavailableError("red")])
        c = self.client(a, FakeProvider("b", script=[ok()]))
        c.complete("hi")
        self.assertEqual((a.calls, self.state(c)), (3, lc.CIRCUIT_OPEN))

    def test_timeout_in_half_open_reopens(self):
        a = FakeProvider("a", script=[lc.LLMTimeoutError("t"), lc.LLMTimeoutError("t")])
        b = FakeProvider("b", script=[ok(), ok()])
        c = self.client(a, b, circuit_failure_threshold=1)
        c.complete("hi")
        self.clock.now += 30
        self.assertEqual(c.complete("hi").provider, "b")
        self.assertEqual((a.calls, c._circuits["a"].opens), (2, 2))

    def test_stream_network_cut_after_fragment_counts(self):
        a = FakeProvider("a", script=[["Ho", lc.ProviderUnavailableError("corte")]])
        c = self.client(a, circuit_failure_threshold=1)
        with self.assertRaises(lc.ProviderUnavailableError):
            list(c.stream("hi"))
        self.assertEqual(self.state(c), lc.CIRCUIT_OPEN)

    def test_other_errors_do_not_open(self):
        errors = (lc.AuthError("x"), lc.BadRequestError("x"), lc.RefusalError("x"), rate_limited(1))
        for error in errors:
            with self.subTest(error=type(error).__name__):
                a = FakeProvider("a", script=[error])
                c = self.client(a, FakeProvider("b", script=[ok()]), max_retries=0,
                                circuit_failure_threshold=1)
                c.complete("hi")
                self.assertEqual(self.state(c), lc.CIRCUIT_CLOSED)

    def test_open_provider_is_not_called(self):
        a = FakeProvider("a", script=[server_error()])
        b = FakeProvider("b", script=[ok(), ok()])
        c = self.client(a, b, circuit_failure_threshold=1)
        c.complete("hi")
        self.clock.now += 29
        self.assertEqual((c.complete("hi").provider, a.calls), ("b", 1))

    def test_recovers_after_successful_probes(self):
        a = FakeProvider("a", script=[server_error(), ok(), ok()])
        c = self.client(a, FakeProvider("b", script=[ok()]), circuit_failure_threshold=1)
        c.complete("hi")
        self.clock.now += 30
        self.assertEqual(c.complete("hi").provider, "a")
        self.assertEqual(self.state(c), lc.CIRCUIT_HALF_OPEN)
        c.complete("hi")
        self.assertEqual(self.state(c), lc.CIRCUIT_CLOSED)

    def test_failed_probe_reopens_without_retrying(self):
        a = FakeProvider("a", script=[server_error(), server_error()])
        b = FakeProvider("b", script=[ok(), ok()])
        c = self.client(a, b, circuit_failure_threshold=1, max_retries=3)
        c.complete("hi")
        self.clock.now += 30
        self.assertEqual(c.complete("hi").provider, "b")
        self.assertEqual((a.calls, self.sleeps, self.state(c)), (2, [], lc.CIRCUIT_OPEN))

    def test_max_opens_stops_calling_provider(self):
        a = FakeProvider("a", script=[server_error(), server_error()])
        b = FakeProvider("b", script=[ok(), ok(), ok()])
        c = self.client(a, b, circuit_failure_threshold=1, circuit_max_opens=2)
        c.complete("hi")
        self.clock.now += 30
        c.complete("hi")
        self.clock.now += 10_000
        self.assertEqual((c.complete("hi").provider, a.calls), ("b", 2))
        with self.assertRaises(lc.CircuitOpenError) as cm:
            c.complete("hi", provider="a")
        self.assertIsNone(cm.exception.retry_after_s)

    def test_reset_circuit(self):
        a = FakeProvider("a", script=[server_error(), ok()])
        c = self.client(a, FakeProvider("b", script=[ok()]), circuit_failure_threshold=1, circuit_max_opens=1)
        c.complete("hi")
        c.reset_circuit("a")
        self.assertEqual(c.complete("hi").provider, "a")
        with self.assertRaises(lc.ConfigError):
            c.reset_circuit("otro")

    def test_all_open_raises_circuit_error_with_soonest_retry(self):
        a = FakeProvider("a", script=[server_error()])
        b = FakeProvider("b", script=[server_error()])
        c = self.client(a, b, circuit_failure_threshold=1)
        with self.assertRaises(lc.AllProvidersFailedError):
            c.complete("hi")
        self.clock.now += 10
        with self.assertRaises(lc.CircuitOpenError) as cm:
            c.complete("hi")
        self.assertEqual(cm.exception.retry_after_s, 20)
        self.assertEqual((a.calls, b.calls), (1, 1))

    def test_stream_5xx_before_first_fragment_uses_other_provider(self):
        a = FakeProvider("a", script=[server_error()])
        c = self.client(a, FakeProvider("b", script=[["ok"]]), circuit_failure_threshold=1)
        s = c.stream("hi")
        self.assertEqual(list(s), ["ok"])
        self.assertEqual((s.response.provider, self.state(c)), ("b", lc.CIRCUIT_OPEN))

    def test_stream_5xx_after_fragment_counts(self):
        a = FakeProvider("a", script=[["Ho", server_error()]])
        c = self.client(a, circuit_failure_threshold=1)
        with self.assertRaises(lc.ProviderUnavailableError):
            list(c.stream("hi"))
        self.assertEqual(self.state(c), lc.CIRCUIT_OPEN)

    def test_stream_success_closes_circuit(self):
        a = FakeProvider("a", script=[server_error(), ["ok"]])
        c = self.client(a, FakeProvider("b", script=[["b"]]), circuit_failure_threshold=1,
                        circuit_half_open_successes=1)
        list(c.stream("hi"))
        self.clock.now += 30
        self.assertEqual(list(c.stream("hi")), ["ok"])
        self.assertEqual(self.state(c), lc.CIRCUIT_CLOSED)

    def test_summary_shows_state(self):
        a = FakeProvider("a", script=[server_error()])
        c = self.client(a, FakeProvider("b", script=[ok()]), circuit_failure_threshold=1)
        c.complete("hi")
        providers = c.summary()["providers"]
        self.assertEqual((providers["a"]["circuit"], providers["b"]["circuit"]), ("open", "closed"))

    def test_reads_settings(self):
        c = lc.LLMClient.from_settings({"LLM_CB_FAILURE_THRESHOLD": "7", "LLM_CB_OPEN_S": "45",
                                        "LLM_CB_HALF_OPEN_SUCCESSES": "4", "LLM_CB_MAX_OPENS": "9"})
        b = c._circuits["openai"]
        self.assertEqual((b.failure_threshold, b.open_s, b.half_open_successes, b.max_opens),
                         (7, 45.0, 4, 9))


class SDKClientConstructionTests(unittest.TestCase):
    """Cómo se crea el cliente de cada SDK, con módulos falsos."""

    ARGS = {"system": None, "max_tokens": 10, "temperature": None}

    def test_anthropic_client_disables_sdk_retries_and_is_reused(self):
        factory = mock.Mock(return_value=object())
        sdk = SimpleNamespace(Anthropic=factory, AnthropicError=type("AnthropicError", (Exception,), {}))
        p = AnthropicProvider("anthropic", "m", api_key="k", timeout_s=12)
        with mock.patch.dict(sys.modules, {"anthropic": sdk}):
            self.assertIs(p._get_client(), p._get_client())
        factory.assert_called_once_with(api_key="k", timeout=12, max_retries=0)

    def test_anthropic_credentials_error_is_auth_error(self):
        error = type("AnthropicError", (Exception,), {})
        sdk = SimpleNamespace(Anthropic=mock.Mock(side_effect=error("sin credenciales")), AnthropicError=error)
        p = AnthropicProvider("anthropic", "m")
        with mock.patch.dict(sys.modules, {"anthropic": sdk}):
            with self.assertRaises(lc.AuthError):
                p.complete("hola", **self.ARGS)

    def test_openai_client_disables_sdk_retries_and_is_reused(self):
        from llm.client.openai_provider import OpenAIProvider
        factory = mock.Mock(return_value=object())
        p = OpenAIProvider("openai", "m", api_key="k", timeout_s=12)
        with mock.patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=factory)}):
            self.assertIs(p._get_client(), p._get_client())
        factory.assert_called_once_with(base_url=None, api_key="k", timeout=12, max_retries=0)

    def test_anthropic_usage_none(self):
        from llm.client.anthropic_provider import usage_from_anthropic
        self.assertEqual(usage_from_anthropic(None), lc.Usage())

    def test_failure_while_open_does_not_extend_wait(self):
        b = lc.CircuitBreaker(failure_threshold=1, open_s=10)
        b.record_failure(0)
        b.record_failure(5)
        self.assertEqual((b.opened_at, b.opens), (0, 1))


class GroqSettingsTests(unittest.TestCase):
    """Los proveedores de tipo `openai` usan Groq por defecto."""

    def test_default_uses_groq(self):
        c = lc.LLMClient.from_settings({"GROQ_API_KEY": "gsk-test"})
        self.assertEqual(c.secondary.options["base_url"], lc.GROQ_BASE_URL)
        self.assertEqual((c.secondary.api_key, c.secondary.model), ("gsk-test", "openai/gpt-oss-20b"))
        self.assertEqual(c.pricing["openai/gpt-oss-20b"], lc.Price(0.075, 0.30, cache_read_per_mtok=0.0375))

    def test_sdk_client_receives_groq_url(self):
        c = lc.LLMClient.from_settings({"GROQ_API_KEY": "gsk-test", "OPENAI_TIMEOUT_S": "12"})
        factory = mock.Mock(return_value=object())
        with mock.patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=factory)}):
            c.secondary._get_client()
        factory.assert_called_once_with(base_url="https://api.groq.com/openai/v1", api_key="gsk-test",
                                        timeout=12.0, max_retries=0)

    def test_groq_key_has_priority_for_groq(self):
        c = lc.LLMClient.from_settings({"GROQ_API_KEY": "gsk-test", "OPENAI_API_KEY": "otra"})
        self.assertEqual(c.secondary.api_key, "gsk-test")

    def test_falls_back_to_openai_key(self):
        c = lc.LLMClient.from_settings({"OPENAI_API_KEY": "gsk-en-openai"})
        self.assertEqual(c.secondary.api_key, "gsk-en-openai")

    def test_groq_key_is_not_sent_to_other_url(self):
        c = lc.LLMClient.from_settings({"GROQ_API_KEY": "gsk-test",
                                        "OPENAI_BASE_URL": "https://api.openai.com/v1"})
        self.assertEqual(c.secondary.options["base_url"], "https://api.openai.com/v1")
        self.assertIsNone(c.secondary.api_key)

    def test_trailing_slash_is_still_groq(self):
        c = lc.LLMClient.from_settings({"GROQ_API_KEY": "gsk-test",
                                        "OPENAI_BASE_URL": "https://api.groq.com/openai/v1/"})
        self.assertEqual((c.secondary.options["base_url"], c.secondary.api_key),
                         (lc.GROQ_BASE_URL, "gsk-test"))

    def test_missing_key_names_groq(self):
        c = lc.LLMClient.from_settings({})
        with mock.patch.dict(sys.modules, {"openai": SimpleNamespace()}):
            with self.assertRaisesRegex(lc.AuthError, "GROQ_API_KEY"):
                c.secondary._get_client()


class SystemPromptTests(unittest.TestCase):
    """load_system_prompt: lee el archivo configurado, solo dentro de prompts/."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.prompts = self.root / "prompts"
        self.prompts.mkdir()
        (self.prompts / "default.md").write_text("prompt por defecto\n", encoding="utf-8")
        (self.prompts / "soporte.txt").write_text("\n  Sos soporte técnico.  \n", encoding="utf-8")

    def load(self, name=None, required=False):
        settings = {} if name is None else {SYSTEM_PROMPT_FILE_KEY: name}
        if required:
            settings[REQUIRES_SYSTEM_PROMPT_KEY] = "true"
        return load_system_prompt(settings, self.prompts)

    def test_loads_configured_file(self):
        self.assertEqual(self.load("soporte.txt"), "Sos soporte técnico.")

    def test_uses_default_without_config(self):
        self.assertEqual(self.load(), "prompt por defecto")
        self.assertEqual(self.load("   "), "prompt por defecto")

    def test_loads_from_subfolder(self):
        (self.prompts / "ventas").mkdir()
        (self.prompts / "ventas" / "base.md").write_text("Sos vendedor.", encoding="utf-8")
        self.assertEqual(self.load("ventas/base.md"), "Sos vendedor.")

    def test_project_default_prompt_exists(self):
        self.assertTrue(load_system_prompt({}))

    def test_not_required_missing_file_is_none_and_warns(self):
        with self.assertLogs("llm", level="WARNING") as logs:
            self.assertIsNone(self.load("otro.md"))
        self.assertIn("otro.md", logs.output[0])

    def test_not_required_without_default_file_is_none_silently(self):
        (self.prompts / "default.md").unlink()
        with self.assertNoLogs("llm", level="WARNING"):
            self.assertIsNone(self.load())

    def test_not_required_empty_file_is_none(self):
        (self.prompts / "vacio.md").write_text("  \n", encoding="utf-8")
        self.assertIsNone(self.load("vacio.md"))

    def test_required_existing_file_works(self):
        self.assertEqual(self.load("soporte.txt", required=True), "Sos soporte técnico.")

    def test_required_missing_file_fails(self):
        with self.assertRaisesRegex(lc.ConfigError, "no existe"):
            self.load("otro.md", required=True)

    def test_required_missing_default_file_fails(self):
        (self.prompts / "default.md").unlink()
        with self.assertRaisesRegex(lc.ConfigError, "no existe"):
            self.load(required=True)

    def test_required_directory_fails(self):
        (self.prompts / "carpeta").mkdir()
        with self.assertRaises(lc.ConfigError):
            self.load("carpeta", required=True)

    def test_required_empty_file_fails(self):
        (self.prompts / "vacio.md").write_text("  \n", encoding="utf-8")
        with self.assertRaisesRegex(lc.ConfigError, "vacío"):
            self.load("vacio.md", required=True)

    def test_requires_flag_values(self):
        self.assertFalse(requires_system_prompt({}))
        for value in ("true", "TRUE", "1", "yes", "si", "sí", "on"):
            with self.subTest(value=value):
                self.assertTrue(requires_system_prompt({REQUIRES_SYSTEM_PROMPT_KEY: value}))
        for value in ("false", "False", "0", "no", "off", "  "):
            with self.subTest(value=value):
                self.assertFalse(requires_system_prompt({REQUIRES_SYSTEM_PROMPT_KEY: value}))

    def test_invalid_requires_flag_fails(self):
        with self.assertRaisesRegex(lc.ConfigError, REQUIRES_SYSTEM_PROMPT_KEY):
            requires_system_prompt({REQUIRES_SYSTEM_PROMPT_KEY: "ture"})

    def test_invalid_encoding_fails(self):
        (self.prompts / "binario.md").write_bytes(b"\xff\xfe\x00")
        with self.assertRaisesRegex(lc.ConfigError, "no se pudo leer"):
            self.load("binario.md")

    def test_cannot_read_outside_prompts(self):
        secret = self.root / "secreto.md"
        secret.write_text("secreto", encoding="utf-8")
        for name in ("../secreto.md", str(secret), "ventas/../../secreto.md"):
            with self.subTest(name=name), self.assertRaisesRegex(lc.ConfigError, "fuera"):
                self.load(name)

    def test_symlink_outside_prompts_fails(self):
        secret = self.root / "secreto.md"
        secret.write_text("secreto", encoding="utf-8")
        (self.prompts / "enlace.md").symlink_to(secret)
        with self.assertRaisesRegex(lc.ConfigError, "fuera"):
            self.load("enlace.md")


class SystemPromptCLITests(unittest.TestCase):
    class Capturing(FakeProvider):
        system = None

        def complete(self, prompt, *, system, max_tokens, temperature):
            self.system = system
            return super().complete(prompt, system=system, max_tokens=max_tokens, temperature=temperature)

        def stream(self, prompt, *, system, max_tokens, temperature):
            self.system = system
            yield from super().stream(prompt, system=system, max_tokens=max_tokens, temperature=temperature)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.prompts = Path(tmp.name)
        # La CLI siempre envía empresa, categorias y prioridad, y valida con RespuestaTicket.
        (self.prompts / "soporte.md").write_text("Sos soporte. {empresa} {prioridad} {categorias}",
                                                 encoding="utf-8")

    def settings(self, file_name, required="false"):
        return {SYSTEM_PROMPT_FILE_KEY: file_name, REQUIRES_SYSTEM_PROMPT_KEY: required,
                "LLM_PRIMARY_PROVIDER": "anthropic", "LLM_SECONDARY_PROVIDER": "openai",
                "LLM_OPTIONAL_PROVIDER": "", "LLM_METRICS_FILE": "off",  # no escribir en data/
                "LLM_INPUT_GUARD": "off",  # el guard se prueba en test_sanitizer.py
                "LLM_OUTPUT_JUDGE": "off", "LLM_JUDGE_SAFETY": "off"}  # el juez, en test_judge.py

    def fake_types(self, script, created):
        def factory(name, model, **kwargs):
            created[name] = self.Capturing(name, model=model, script=script if name == "anthropic" else ())
            return created[name]
        return {"anthropic": factory, "openai": factory}

    def run_cli(self, file_name, script, *args, required="false"):
        """Corre la CLI con el from_settings real y proveedores falsos."""
        import main as cli
        out, created = io.StringIO(), {}
        with mock.patch("config.config.PROMPTS_DIR", self.prompts), \
                mock.patch.dict("os.environ", self.settings(file_name, required)), \
                mock.patch("llm.client.client.provider_types", return_value=self.fake_types(script, created)), \
                mock.patch.object(cli.logging, "basicConfig"), contextlib.redirect_stdout(out), \
                capture_cli_logs(io.StringIO()):
            code = cli.main(["pregunta", "--env-file", "/no/existe/.env", "--var", "prioridad=alta", *args])
        return code, out.getvalue(), created.get("anthropic")

    SYSTEM = "Sos soporte. EMPRESA_SOL alta " + ", ".join(CATEGORIAS)

    def test_complete_uses_configured_file(self):
        code, _, a = self.run_cli("soporte.md", [ok(CATEGORIA_OK)])
        self.assertEqual((code, a.system), (0, self.SYSTEM))

    def test_stream_uses_configured_file(self):
        code, _, a = self.run_cli("soporte.md", [["hola"]], "--stream")
        self.assertEqual((code, a.system), (0, self.SYSTEM))

    def test_cli_does_not_accept_system_argument(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            self.run_cli("soporte.md", [ok()], "--system", "Otro")
        self.assertEqual(cm.exception.code, 2)

    def test_required_missing_file_returns_2_without_creating_providers(self):
        code, out, a = self.run_cli("no-existe.md", [ok()], required="true")
        self.assertEqual((code, a), (2, None))
        self.assertEqual(json.loads(out)["error"]["type"], "ConfigError")  # también sale en JSON

    def test_not_required_missing_file_runs_without_system(self):
        with self.assertLogs("llm", level="WARNING"):
            code, _, a = self.run_cli("no-existe.md", [ok(CATEGORIA_OK)])
        self.assertEqual((code, a.calls, a.system), (0, 1, None))

    def test_invalid_requires_value_returns_2(self):
        code, _, a = self.run_cli("soporte.md", [ok()], required="ture")
        self.assertEqual((code, a), (2, None))


    def test_var_arguments_complete_template(self):
        (self.prompts / "v.py").write_text('TEMPLATE = "Soporte de {empresa}, {prioridad}. {categorias}"',
                                           encoding="utf-8")
        code, _, a = self.run_cli("v.py", [ok(CATEGORIA_OK)], "--var", "empresa=Acme", "--var", "prioridad=a=b")
        self.assertEqual((code, a.system), (0, "Soporte de Acme, a=b. " + ", ".join(CATEGORIAS)))

    def test_missing_var_returns_1_without_calling(self):
        (self.prompts / "v.py").write_text('TEMPLATE = "{empresa} {prioridad} {categorias} {idioma}"', encoding="utf-8")
        code, out, a = self.run_cli("v.py", [ok()])
        self.assertEqual((code, a.calls), (1, 0))
        self.assertIn("idioma", out)

    def test_invalid_var_format_exits_2(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            self.run_cli("soporte.md", [ok()], "--var", "sin-igual")
        self.assertEqual(cm.exception.code, 2)


class PromptTemplateTests(unittest.TestCase):
    def test_renders_variables(self):
        t = PromptTemplate("Soporte de {empresa}, prioridad {prioridad}")
        self.assertEqual(t.variables, {"empresa", "prioridad"})
        self.assertEqual(t.render({"empresa": "Acme", "prioridad": 1}), "Soporte de Acme, prioridad 1")

    def test_repeated_variable(self):
        self.assertEqual(PromptTemplate("{a} y {a}").render({"a": "x"}), "x y x")

    def test_list_is_joined_with_commas(self):
        t = PromptTemplate("Categorias: {categorias}")
        self.assertEqual(t.render({"categorias": ["billing", "technical"]}), "Categorias: billing, technical")
        self.assertEqual(t.render({"categorias": ("a", "b")}), "Categorias: a, b")

    def test_without_variables(self):
        self.assertEqual(PromptTemplate("Fijo").render(), "Fijo")

    def test_missing_variable_fails(self):
        with self.assertRaisesRegex(lc.PromptVariablesError, "faltan: b"):
            PromptTemplate("{a} {b}").render({"a": 1})

    def test_none_counts_as_missing(self):
        with self.assertRaisesRegex(lc.PromptVariablesError, "faltan: a"):
            PromptTemplate("{a}").render({"a": None})

    def test_unknown_variable_fails(self):
        with self.assertRaisesRegex(lc.PromptVariablesError, "no existen en el template: z"):
            PromptTemplate("{a}").render({"a": 1, "z": 2})

    def test_empty_values_are_allowed(self):
        self.assertEqual(PromptTemplate("[{a}]").render({"a": ""}), "[]")
        self.assertEqual(PromptTemplate("[{a}]").render({"a": 0}), "[0]")

    def test_value_with_braces_is_not_interpreted(self):
        t = PromptTemplate("{a} {b}")
        self.assertEqual(t.render({"a": "{b}", "b": "{a.__class__}"}), "{b} {a.__class__}")

    def test_literal_braces(self):
        t = PromptTemplate('JSON: {{"x": {valor}}}')
        self.assertEqual(t.variables, {"valor"})
        self.assertEqual(t.render({"valor": 1}), 'JSON: {"x": 1}')

    def test_invalid_templates_fail(self):
        for text in ("{", "}", "{}", "{0}", "{a.b}", "{a[0]}", "{a!r}", "{a:>3}", "{a b}"):
            with self.subTest(text=text), self.assertRaises(lc.ConfigError):
                PromptTemplate(text)

    def test_project_system_v3_has_no_ticket(self):
        text = load_system_prompt({SYSTEM_PROMPT_FILE_KEY: "system_v3.py"})
        variables = PromptTemplate(text).variables
        self.assertIn("empresa", variables)
        self.assertNotIn("ticket_texto", variables)


class PythonTemplateFileTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.prompts = Path(tmp.name)

    def load(self, source):
        (self.prompts / "v.py").write_text(source, encoding="utf-8")
        return load_system_prompt({SYSTEM_PROMPT_FILE_KEY: "v.py"}, self.prompts)

    def test_reads_template_constant(self):
        self.assertEqual(self.load('TEMPLATE = """Hola {a}\n"""\n'), "Hola {a}")

    def test_reads_annotated_constant(self):
        self.assertEqual(self.load('TEMPLATE: str = "Hola"'), "Hola")

    def test_does_not_execute_file(self):
        marker = self.prompts / "ejecutado"
        self.assertEqual(self.load(f'open({str(marker)!r}, "w")\nTEMPLATE = "Hola"'), "Hola")
        self.assertFalse(marker.exists())

    def test_invalid_python_files_fail(self):
        for source in ("OTRO = 'x'", "TEMPLATE = 1", "TEMPLATE = 'a'.upper()", "TEMPLATE = f'{1}'", "TEMPLATE ="):
            with self.subTest(source=source), self.assertRaises(lc.ConfigError):
                self.load(source)

    def test_empty_template_is_none_when_optional(self):
        self.assertIsNone(self.load('TEMPLATE = "  "'))


class ClientTemplateTests(unittest.TestCase):
    TEMPLATE = "Soporte de {empresa}. Prioridad: {prioridad}"
    VALUES = {"empresa": "Acme", "prioridad": "alta"}
    FINAL = "Soporte de Acme. Prioridad: alta"

    def client(self, *providers, **kw):
        return make_client(*providers, system_prompt=self.TEMPLATE, **kw)

    def test_complete_builds_final_system(self):
        a = SystemPromptCLITests.Capturing("a", script=[ok()])
        self.client(a).complete("mi ticket", variables=self.VALUES)
        self.assertEqual(a.system, self.FINAL)

    def test_each_call_uses_its_variables(self):
        a = SystemPromptCLITests.Capturing("a", script=[ok(), ok()])
        c = self.client(a)
        c.complete("hi", variables=self.VALUES)
        c.complete("hi", variables={"empresa": "Otra", "prioridad": "baja"})
        self.assertEqual(a.system, "Soporte de Otra. Prioridad: baja")
        self.assertEqual(c.system_prompt, self.TEMPLATE)

    def test_stream_builds_final_system(self):
        a = SystemPromptCLITests.Capturing("a", script=[["ok"]])
        list(self.client(a).stream("hi", variables=self.VALUES))
        self.assertEqual(a.system, self.FINAL)

    def test_retry_and_fallback_use_same_final_system(self):
        a = SystemPromptCLITests.Capturing("a", script=[lc.ProviderUnavailableError("503"), lc.AuthError("x")])
        b = SystemPromptCLITests.Capturing("b", script=[ok()])
        self.client(a, b).complete("hi", variables=self.VALUES)
        self.assertEqual((a.calls, a.system, b.system), (2, self.FINAL, self.FINAL))

    def test_user_message_stays_out_of_system(self):
        a = FakeProvider("a", script=[ok()])
        with mock.patch.object(a, "complete", wraps=a.complete) as call:
            self.client(a).complete("mi ticket", variables=self.VALUES)
        self.assertEqual(call.call_args.args, ("mi ticket",))
        self.assertNotIn("mi ticket", call.call_args.kwargs["system"])

    def test_missing_variable_fails_before_calling(self):
        a = FakeProvider("a", script=[ok()])
        with self.assertRaises(lc.PromptVariablesError):
            self.client(a).complete("hi", variables={"empresa": "Acme"})
        self.assertEqual(a.calls, 0)

    def test_stream_missing_variable_fails_immediately(self):
        a = FakeProvider("a", script=[["ok"]])
        with self.assertRaises(lc.PromptVariablesError):
            self.client(a).stream("hi")
        self.assertEqual(a.calls, 0)

    def test_unknown_variable_fails_before_calling(self):
        a = FakeProvider("a", script=[ok()])
        with self.assertRaises(lc.PromptVariablesError):
            self.client(a).complete("hi", variables={**self.VALUES, "emprsa": "x"})
        self.assertEqual(a.calls, 0)

    def test_without_template_variables_are_ignored(self):
        a = SystemPromptCLITests.Capturing("a", script=[ok()])
        make_client(a).complete("hi", variables={"x": 1})
        self.assertIsNone(a.system)

    def test_exposes_required_variables(self):
        self.assertEqual(self.client(FakeProvider("a")).system_prompt_variables, {"empresa", "prioridad"})
        self.assertEqual(make_client(FakeProvider("a")).system_prompt_variables, frozenset())

    def test_invalid_template_fails_at_startup(self):
        with self.assertRaises(lc.ConfigError):
            make_client(FakeProvider("a"), system_prompt="{a.b}")

    def test_budget_counts_final_system(self):
        a, b = FakeProvider("a", script=[ok()]), FakeProvider("b", script=[ok()])
        c = make_client(a, b, system_prompt="{texto}", max_cost_per_request_usd=0.0005)
        with self.assertRaises(lc.BudgetExceededError):
            c.complete("hi", variables={"texto": "x" * 3000}, max_tokens=1)
        self.assertEqual((a.calls, b.calls), (0, 0))


class JSONResponseTests(unittest.TestCase):
    """complete() valida con json.loads; stream() no."""

    def test_parses_objects_and_other_json_values(self):
        for text, expected in (('{"a": 1}', {"a": 1}), ("[1, 2]", [1, 2]), ('"hola"', "hola"),
                               ("3", 3), ("null", None), ('  {"a": 1}\n', {"a": 1})):
            with self.subTest(text=text):
                self.assertEqual(lc.parse_json_response(text), expected)

    def test_accepts_markdown_fence(self):
        for text in ('```json\n{"a": 1}\n```', '```\n{"a": 1}\n```', '  ```json {"a": 1} ```  '):
            with self.subTest(text=text):
                self.assertEqual(lc.parse_json_response(text), {"a": 1})

    def test_rejects_invalid_json(self):
        for text in ("", "hola", "{'a': 1}", '{"a": 1', 'Respuesta: {"a": 1}', '{"a": 1} y algo más',
                     '```json\n{"a": \n```', "NaN y texto"):
            with self.subTest(text=text), self.assertRaises(lc.InvalidJSONResponseError) as cm:
                lc.parse_json_response(text, "p")
            self.assertEqual((cm.exception.text, cm.exception.provider), (text, "p"))
            self.assertFalse(cm.exception.retryable)

    def test_response_has_parsed_data(self):
        r = make_client(FakeProvider("a", script=[ok('{"category": "billing"}')])).complete("hi")
        self.assertEqual(r.data, {"category": "billing"})
        self.assertEqual(r.to_dict()["data"], {"category": "billing"})

    def test_invalid_json_falls_back_and_is_charged(self):
        a = FakeProvider("a", script=[ok("no es json")])
        b = FakeProvider("b", script=[ok('{"ok": true}')])
        c = make_client(a, b)
        r = c.complete("hi")
        self.assertEqual((r.provider, r.data, a.calls), ("b", {"ok": True}, 1))
        stats = c.summary()["providers"]["a"]
        self.assertEqual((stats["errors"], stats["ok"]), (1, 0))
        self.assertAlmostEqual(stats["cost_usd"], (1000 * 1 + 500 * 2) / 1e6)
        self.assertAlmostEqual(c.spent_usd, stats["cost_usd"] + r.cost_usd)

    def test_invalid_json_everywhere(self):
        c = make_client(FakeProvider("a", script=[ok("x")]), FakeProvider("b", script=[ok("y")]))
        with self.assertRaises(lc.AllProvidersFailedError) as cm:
            c.complete("hi")
        self.assertEqual([type(e) for e in cm.exception.errors], [lc.InvalidJSONResponseError] * 2)

    def test_invalid_json_does_not_open_circuit(self):
        a = FakeProvider("a", script=[ok("x")] * 3)
        b = FakeProvider("b", script=[ok()] * 3)
        c = make_client(a, b, circuit_failure_threshold=1)
        for _ in range(3):
            c.complete("hi")
        self.assertEqual((a.calls, c._circuits["a"].state), (3, lc.CIRCUIT_CLOSED))

    def test_stream_is_not_validated(self):
        s = make_client(FakeProvider("a", script=[["texto ", "libre"]])).stream("hi")
        self.assertEqual("".join(s), "texto libre")
        self.assertIsNone(s.response.data)

    def test_anthropic_does_not_send_response_format(self):
        p = AnthropicProvider("anthropic", "claude-opus-5-5", api_key="k")
        calls = []
        p._client = SimpleNamespace(messages=SimpleNamespace(
            create=lambda **kw: calls.append(kw) or anthropic_message('{"a": 1}')))
        p._sdk = fake_sdk()
        p.complete("hola", system=None, max_tokens=10, temperature=None)
        self.assertNotIn("response_format", calls[0])
        self.assertNotIn("output_config", calls[0])


class RespuestaTicketTests(unittest.TestCase):
    """schemas.RespuestaTicket: {answer, confidence, category, actions} y nada más."""

    def test_accepts_valid_responses(self):
        for data in (respuesta(), respuesta("other", actions=[]), respuesta("account", confidence=0),
                     respuesta("technical", confidence=1), respuesta(actions=["a"] * MAX_ACTIONS)):
            with self.subTest(data=data):
                r = RespuestaTicket.model_validate(data)
                self.assertEqual((r.category, r.actions), (data["category"], data["actions"]))

    def test_every_valid_category(self):
        for cat in CATEGORIAS:
            with self.subTest(cat=cat):
                self.assertEqual(RespuestaTicket.model_validate(respuesta(cat)).category, cat)

    def test_strips_text(self):
        r = RespuestaTicket.model_validate(respuesta(answer="  hola  ", actions=[" a "]))
        self.assertEqual((r.answer, r.actions), ("hola", ["a"]))

    def test_rejects_invalid_responses(self):
        cases = {
            "categoría fuera de la lista": respuesta("otra"),
            "categoría con mayúscula": respuesta("Billing"),
            "categoría vacía": respuesta(""),
            "answer vacío": respuesta(answer="   "),
            "answer no texto": respuesta(answer=1),
            "confidence > 1": respuesta(confidence=1.5),
            "confidence < 0": respuesta(confidence=-0.1),
            "confidence texto": respuesta(confidence="0.9"),
            "confidence bool": respuesta(confidence=True),
            "confidence null": respuesta(confidence=None),
            "actions no lista": respuesta(actions="llamar"),
            "acción vacía": respuesta(actions=["ok", " "]),
            "acción no texto": respuesta(actions=[1]),
            "demasiadas acciones": respuesta(actions=["a"] * (MAX_ACTIONS + 1)),
            "campo de más": respuesta(extra=1),
            "campo en español": {**{k: v for k, v in respuesta().items() if k != "category"},
                                 "categoria": "billing"},
            "lista": [respuesta()],
        }
        for field in ("answer", "confidence", "category", "actions"):
            cases[f"falta {field}"] = {k: v for k, v in respuesta().items() if k != field}
        for name, data in cases.items():
            with self.subTest(name), self.assertRaises(ValidationError):
                RespuestaTicket.model_validate(data)

    def test_categorias_come_from_the_class(self):
        self.assertEqual(CATEGORIAS, ("billing", "technical", "account", "other"))
        schema = RespuestaTicket.model_json_schema()
        self.assertEqual(schema["properties"]["category"]["enum"], list(CATEGORIAS))
        self.assertEqual(set(schema["required"]), {"answer", "confidence", "category", "actions"})
        self.assertFalse(schema["additionalProperties"])


class ResponseModelTests(unittest.TestCase):
    """complete(response_model=...): un JSON fuera de formato se trata igual que un JSON inválido."""

    Model = RespuestaTicket

    def test_data_is_model_instance(self):
        r = make_client(FakeProvider("a", script=[ok(respuesta_json("billing"))])).complete(
            "hi", response_model=self.Model)
        self.assertIsInstance(r.data, self.Model)
        self.assertEqual(r.data.category, "billing")
        self.assertEqual(r.to_dict()["data"], {"reasoning": None, **respuesta()})  # reasoning es opcional

    def test_schema_error_falls_back_without_retrying_and_is_charged(self):
        a = FakeProvider("a", script=[ok(respuesta_json("otra")), ok(respuesta_json("billing"))])
        b = FakeProvider("b", script=[ok(respuesta_json("technical"))])
        c = make_client(a, b)
        r = c.complete("hi", response_model=self.Model)
        self.assertEqual((r.provider, r.data.category, a.calls, b.calls), ("b", "technical", 1, 1))
        stats = c.summary()["providers"]["a"]
        self.assertEqual((stats["errors"], stats["ok"]), (1, 0))
        self.assertGreater(stats["cost_usd"], 0)

    def test_schema_error_everywhere(self):
        c = make_client(FakeProvider("a", script=[ok(respuesta_json("otra"))]),
                        FakeProvider("b", script=[ok("no es json")]))
        with self.assertRaises(lc.AllProvidersFailedError) as cm:
            c.complete("hi", response_model=self.Model)
        schema_error, json_error = cm.exception.errors
        self.assertIs(type(schema_error), lc.InvalidResponseSchemaError)
        self.assertIs(type(json_error), lc.InvalidJSONResponseError)
        self.assertIsInstance(schema_error, lc.InvalidJSONResponseError)
        self.assertFalse(schema_error.retryable)
        self.assertEqual((schema_error.provider, schema_error.text), ("a", respuesta_json("otra")))
        self.assertEqual(schema_error.errors[0]["loc"], ("category",))
        self.assertIn("category", str(schema_error))

    def test_schema_error_does_not_open_circuit(self):
        a = FakeProvider("a", script=[ok(respuesta_json("x"))] * 3)
        b = FakeProvider("b", script=[ok(respuesta_json("billing"))] * 3)
        c = make_client(a, b, circuit_failure_threshold=1)
        for _ in range(3):
            c.complete("hi", response_model=self.Model)
        self.assertEqual((a.calls, c._circuits["a"].state), (3, lc.CIRCUIT_CLOSED))

    def test_fenced_json_is_validated(self):
        r = make_client(FakeProvider("a", script=[ok(f'```json\n{respuesta_json("technical")}\n```')])).complete(
            "hi", response_model=self.Model)
        self.assertEqual(r.data.category, "technical")

    def test_without_model_any_json_is_accepted(self):
        r = make_client(FakeProvider("a", script=[ok('{"otra": 1}')])).complete("hi")
        self.assertEqual(r.data, {"otra": 1})


class ClientSystemPromptTests(unittest.TestCase):
    """El cliente siempre usa el prompt de prompts/."""

    class Capturing(SystemPromptCLITests.Capturing):
        pass

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.prompts = Path(tmp.name)
        (self.prompts / "soporte.md").write_text("Sos soporte.", encoding="utf-8")
        patcher = mock.patch("config.config.PROMPTS_DIR", self.prompts)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_from_settings_loads_folder_prompt(self):
        c = lc.LLMClient.from_settings({SYSTEM_PROMPT_FILE_KEY: "soporte.md"})
        self.assertEqual(c.system_prompt, "Sos soporte.")

    def test_from_settings_fails_when_required_prompt_is_missing(self):
        with self.assertRaisesRegex(lc.ConfigError, "no existe"):
            lc.LLMClient.from_settings({SYSTEM_PROMPT_FILE_KEY: "no-existe.md",
                                        REQUIRES_SYSTEM_PROMPT_KEY: "true"})

    def test_from_settings_without_prompt_is_none(self):
        self.assertIsNone(lc.LLMClient.from_settings({}).system_prompt)

    def test_overrides_cannot_replace_folder_prompt(self):
        c = lc.LLMClient.from_settings({SYSTEM_PROMPT_FILE_KEY: "soporte.md"}, system_prompt="Otro")
        self.assertEqual(c.system_prompt, "Sos soporte.")

    def test_system_prompt_is_read_only(self):
        c = make_client(FakeProvider("a"), system_prompt="Sos soporte.")
        with self.assertRaises(AttributeError):
            c.system_prompt = "Otro"

    def test_calls_do_not_accept_another_system(self):
        c = make_client(FakeProvider("a"), system_prompt="Sos soporte.")
        with self.assertRaises(TypeError):
            c.complete("hi", system="Otro")
        with self.assertRaises(TypeError):
            c.stream("hi", system="Otro")

    def test_same_prompt_on_retry_and_fallback(self):
        a = self.Capturing("a", script=[lc.ProviderUnavailableError("503"), lc.AuthError("x")])
        b = self.Capturing("b", script=[ok()])
        make_client(a, b, system_prompt="Sos soporte.").complete("hi")
        self.assertEqual((a.calls, a.system, b.system), (2, "Sos soporte.", "Sos soporte."))

    def test_stream_fallback_uses_same_prompt(self):
        a = self.Capturing("a", script=[lc.AuthError("x")])
        b = self.Capturing("b", script=[["ok"]])
        list(make_client(a, b, system_prompt="Sos soporte.").stream("hi"))
        self.assertEqual((a.system, b.system), ("Sos soporte.", "Sos soporte."))

    def test_prompt_counts_for_budget(self):
        a = FakeProvider("a", script=[ok()])
        b = FakeProvider("b", script=[ok()])
        c = make_client(a, b, system_prompt="x" * 3000, max_cost_per_request_usd=0.0005)
        with self.assertRaises(lc.BudgetExceededError):
            c.complete("hi", max_tokens=1)
        self.assertEqual((a.calls, b.calls), (0, 0))


class CLITests(unittest.TestCase):
    """main.py con el cliente reemplazado: no lee configuración real ni llama a APIs."""

    def run_cli(self, client, *args):
        """Devuelve (código, stdout + logs). `self.stdout` y `self.logs` quedan por separado."""
        import main as cli
        out, logs = io.StringIO(), io.StringIO()
        with mock.patch.object(cli.LLMClient, "from_settings", return_value=client), \
                mock.patch.dict("os.environ", {"LLM_METRICS_FILE": "off"}), \
                mock.patch.object(cli.InputSanitizer, "from_settings", return_value=cli.InputSanitizer()), \
                mock.patch.object(cli.ResponseJudge, "from_settings", return_value=cli.ResponseJudge()), \
                mock.patch.object(cli.logging, "basicConfig"), contextlib.redirect_stdout(out), \
                capture_cli_logs(logs):
            code = cli.main(["pregunta", "--env-file", "/no/existe/.env", "--var", "prioridad=alta", *args])
        self.stdout, self.logs = out.getvalue(), logs.getvalue()
        return code, self.stdout + self.logs

    TEMPLATE = "{empresa} | {prioridad} | {categorias}"

    def test_default_empresa_and_categorias_from_schema(self):
        a = FakeProvider("a", script=[ok(CATEGORIA_OK)])
        self.assertEqual(self.run_cli(make_client(a, system_prompt=self.TEMPLATE))[0], 0)
        self.assertEqual(a.systems[-1], "EMPRESA_SOL | alta | " + ", ".join(CATEGORIAS))

    def test_empresa_can_be_overridden(self):
        a = FakeProvider("a", script=[ok(CATEGORIA_OK)])
        self.run_cli(make_client(a, system_prompt=self.TEMPLATE), "--var", "empresa=Otra")
        self.assertTrue(a.systems[-1].startswith("Otra | alta | "))

    def test_prioridad_is_required(self):
        import main as cli
        for args in ([], ["--var", "empresa=Otra"], ["--var", "prioridad="], ["--var", "prioridad=  "]):
            err = io.StringIO()
            with self.subTest(args=args), mock.patch.object(cli.LLMClient, "from_settings") as fs, \
                    contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
                cli.main(["pregunta", "--env-file", "/no/existe/.env", *args])
            self.assertEqual(cm.exception.code, 2)
            self.assertIn("prioridad", err.getvalue())
            fs.assert_not_called()

    def test_complete_prints_response(self):
        code, out = self.run_cli(make_client(FakeProvider("a", script=[ok(respuesta_json("billing"))])))
        self.assertEqual(code, 0)
        # por stdout sale solo la salida del request, en JSON; lo demás va a los logs
        out_json = json.loads(self.stdout)
        self.assertEqual(list(out_json), ["answer", "confidence", "category", "actions", "model", "latency_s", "cost_usd", "fallback", "error", "rejected"])
        self.assertEqual({k: out_json[k] for k in respuesta("billing")}, respuesta("billing"))
        self.assertEqual((out_json["model"], out_json["cost_usd"], out_json["fallback"], out_json["error"]),
                         ("cheap", 0.002, None, None))
        self.assertIn("confidence: categorizer 0.90 (judge off)", self.logs)
        self.assertIn('"spent_usd"', self.logs)
        self.assertIn('"category": "billing"', out)
        self.assertIn("--- provider: a / model: cheap", out)
        self.assertIn('"spent_usd"', out)

    def test_stream_prints_text_once(self):
        code, out = self.run_cli(make_client(FakeProvider("a", script=[["fragmen", "tado"]])), "--stream")
        self.assertEqual(code, 0)
        self.assertEqual(out.count("fragmentado"), 1)

    def test_forced_provider(self):
        a, b = FakeProvider("a"), FakeProvider("b", script=[ok(respuesta_json("other"))])
        code, out = self.run_cli(make_client(a, b), "--provider", "b")
        self.assertEqual((code, a.calls), (0, 0))
        self.assertIn('"category": "other"', out)

    def test_llm_error_returns_1(self):
        c = make_client(FakeProvider("a", script=[lc.AuthError("x")]),
                        FakeProvider("b", script=[lc.AuthError("y")]))
        code, out = self.run_cli(c)
        self.assertEqual(code, 1)
        self.assertIn("ERROR:", out)
        self.assertIn('"spent_usd"', out)  # las métricas se muestran igual

    def test_template_with_categorias_validates_response(self):
        a = FakeProvider("a", script=[ok(respuesta_json("otra"))])
        b = FakeProvider("b", script=[ok(respuesta_json("technical"))])
        c = make_client(a, b, system_prompt=self.TEMPLATE)
        code, out = self.run_cli(c)
        self.assertEqual((code, a.calls, b.calls), (0, 1, 1))
        self.assertIn("--- provider: b / ", out)
        self.assertEqual(b.systems[-1], "EMPRESA_SOL | alta | " + ", ".join(CATEGORIAS))

    def test_invalid_schema_everywhere_returns_3(self):
        c = make_client(FakeProvider("a", script=[ok('{"respuesta": "x"}')]),
                        FakeProvider("b", script=[ok(respuesta_json("Billing"))]),
                        system_prompt=self.TEMPLATE)
        code, out = self.run_cli(c)
        self.assertEqual(code, 3)
        self.assertIn("RespuestaTicket", out)
        self.assertIn('"spent_usd"', out)  # las métricas se muestran igual

    def test_invalid_json_and_schema_mixed_returns_3(self):
        c = make_client(FakeProvider("a", script=[ok("no es json")]),
                        FakeProvider("b", script=[ok(respuesta_json("otra"))]))
        self.assertEqual(self.run_cli(c)[0], 3)

    def test_invalid_schema_and_other_error_returns_1(self):
        c = make_client(FakeProvider("a", script=[ok(respuesta_json("otra"))]),
                        FakeProvider("b", script=[lc.AuthError("key")]))
        self.assertEqual(self.run_cli(c)[0], 1)

    def test_invalid_schema_with_forced_provider_returns_3(self):
        c = make_client(FakeProvider("a", script=[ok(respuesta_json("otra"))]), FakeProvider("b"))
        self.assertEqual(self.run_cli(c, "--provider", "a")[0], 3)

    def test_exit_code_function(self):
        import main as cli
        schema = lc.InvalidResponseSchemaError("x")
        self.assertEqual(cli.exit_code(lc.AllProvidersFailedError([schema, lc.InvalidJSONResponseError("y")])), 3)
        self.assertEqual(cli.exit_code(schema), 3)
        self.assertEqual(cli.exit_code(lc.AllProvidersFailedError([schema, lc.RateLimitError("429")])), 1)
        self.assertEqual(cli.exit_code(lc.AllProvidersFailedError([])), 1)
        self.assertEqual(cli.exit_code(lc.CircuitOpenError("abierto")), 1)

    def test_categorias_from_console_are_ignored(self):
        a = FakeProvider("a", script=[ok(respuesta_json("billing"))])
        c = make_client(a, system_prompt=self.TEMPLATE)
        code, _ = self.run_cli(c, "--var", "categorias=otra")
        self.assertEqual(code, 0)
        self.assertEqual(a.systems[-1], "EMPRESA_SOL | alta | " + ", ".join(CATEGORIAS))

    def test_response_is_always_validated(self):
        c = make_client(FakeProvider("a", script=[ok('{"libre": 1}')]),
                        FakeProvider("b", script=[ok(respuesta_json("account"))]))
        code, out = self.run_cli(c)
        self.assertEqual(code, 0)
        self.assertIn("--- provider: b / ", out)

    def test_template_without_categorias_fails(self):
        c = make_client(FakeProvider("a"), system_prompt="Sos soporte.")
        code, out = self.run_cli(c)
        self.assertEqual(code, 1)
        self.assertIn("categorias", out)

    def test_stream_error_returns_1(self):
        c = make_client(FakeProvider("a", script=[["Ho", lc.ProviderUnavailableError("corte")]]))
        code, out = self.run_cli(c, "--stream")
        self.assertEqual(code, 1)
        self.assertIn("Ho", out)
        self.assertIn("ERROR:", out)

    def test_config_error_returns_2(self):
        import main as cli
        out = io.StringIO()
        with mock.patch.object(cli.LLMClient, "from_settings", side_effect=lc.ConfigError("mal")), \
                mock.patch.object(cli.logging, "basicConfig"), contextlib.redirect_stdout(out), \
                capture_cli_logs(io.StringIO()):
            code = cli.main(["pregunta", "--env-file", "/no/existe/.env", "--var", "prioridad=alta"])
        self.assertEqual(code, 2)
        error = json.loads(out.getvalue())["error"]
        self.assertEqual((error["llm"], error["type"]), (None, "ConfigError"))


class CredentialsTests(unittest.TestCase):
    """Verificación de API key y modelo (GET /models/{modelo}), sin generar tokens."""

    def setUp(self):
        self.sdk = fake_sdk()

    def with_models(self, p, result):
        self.retrieved = []

        def retrieve(model):
            self.retrieved.append(model)
            if isinstance(result, Exception):
                raise result
            return SimpleNamespace(id=model)

        def list_models():
            self.retrieved.append("*")
            if isinstance(result, Exception):
                raise result
            return [SimpleNamespace(id=i) for i in (result or [p.model])]

        p._client = SimpleNamespace(models=SimpleNamespace(retrieve=retrieve, list=list_models))
        p._sdk = self.sdk
        return p

    def anthropic(self, result, model="cheap"):
        return self.with_models(AnthropicProvider("anthropic", model, api_key="k"), result)

    def openai(self, result, model="gpt-x"):
        from llm.client.openai_provider import OpenAIProvider
        return self.with_models(OpenAIProvider("openai", model, api_key="k"), result)

    def test_providers_retrieve_their_model(self):
        self.anthropic(None, model="claude-opus-5-5").check_credentials()
        self.assertEqual(self.retrieved, ["claude-opus-5-5"])
        # OpenAI/Groq: la lista de modelos (un nombre con "/" daría 404 en /models/{id}).
        self.openai(None, model="openai/gpt-oss-120b").check_credentials()
        self.assertEqual(self.retrieved, ["*"])
        self.openai(["models/gemini-2.5-flash"], model="gemini-2.5-flash").check_credentials()

    def test_openai_model_missing_from_list(self):
        c = make_client(self.openai(["otro-modelo"], model="cheap"))
        row = c.check_credentials()[0]
        self.assertEqual(row["status"], "model_not_found")
        self.assertIn("cheap no está en la lista", row["error"])

    def test_statuses(self):
        key = "sk-secreta-1234"
        c = make_client(self.anthropic(self.sdk.APIStatusError(f"Incorrect API key {key}", 401)),
                        self.openai(self.sdk.APIStatusError("model not found", 404), model="cheap"),
                        optional=FakeProvider("fake"))
        rows = c.check_credentials()
        self.assertEqual([(r["slot"], r["provider"], r["status"]) for r in rows],
                         [("primary", "anthropic", "rejected"), ("secondary", "openai", "model_not_found"),
                          ("optional", "fake", "unchecked")])
        # De una key rechazada no se muestra el mensaje del proveedor: puede repetir la key.
        self.assertEqual(rows[0]["error"], "the provider answered HTTP 401")
        self.assertNotIn(key, json.dumps(rows))

    def test_missing_key_is_rejected_with_our_message(self):
        from llm.client.openai_provider import OpenAIProvider
        c = make_client(OpenAIProvider("openai", "cheap", base_url=lc.GROQ_BASE_URL))
        row = c.check_credentials()[0]
        self.assertEqual((row["status"], row["error"]), ("rejected", "falta GROQ_API_KEY en el .env"))

    def test_unusable_sdk_is_reported(self):
        p = AnthropicProvider("anthropic", "cheap", api_key="k")
        with mock.patch.dict(sys.modules, {"anthropic": None}):
            row = make_client(p).check_credentials()[0]
        self.assertEqual(row["status"], "config")
        self.assertIn("SDK no instalado", row["error"])

    def test_gemini_400_invalid_key_is_rejected(self):
        c = make_client(self.openai(self.sdk.APIStatusError("Invalid Auth key.", 400), model="cheap"))
        row = c.check_credentials()[0]
        self.assertEqual((row["status"], row["error"]), ("rejected", "the provider answered HTTP 400 (invalid key)"))

    def test_anthropic_without_any_credential_is_rejected(self):
        p = self.anthropic(TypeError("Could not resolve authentication method"))
        row = make_client(p).check_credentials()[0]
        self.assertEqual(row["status"], "rejected")
        self.assertIn("ANTHROPIC_API_KEY is missing", row["error"])

    def test_unexpected_exception_does_not_stop_the_check(self):
        c = make_client(self.openai(RuntimeError("raro"), model="cheap"), FakeProvider("fake"))
        rows = c.check_credentials()
        self.assertEqual([r["status"] for r in rows], ["error", "unchecked"])

    def test_network_error_is_unverified(self):
        c = make_client(self.openai(self.sdk.APIConnectionError("sin red"), model="cheap"))
        self.assertEqual(c.check_credentials()[0]["status"], "error")

    def test_pipeline_logs_one_line_per_model(self):
        from llm.pipeline import TicketPipeline
        cat = make_client(self.anthropic(None), FakeProvider("fake"))
        with self.assertLogs("llm.pipeline", "INFO") as logs:
            TicketPipeline(cat).check_credentials()
        text = "\n".join(logs.output)
        self.assertIn("credentials OK: categorizer · primary anthropic:cheap", text)
        self.assertIn("credentials not checked: categorizer · secondary fake:cheap", text)

    def test_pipeline_logs_rejected_as_error(self):
        from llm.pipeline import TicketPipeline
        cat = make_client(self.anthropic(self.sdk.APIStatusError("bad key", 401)))
        with self.assertLogs("llm.pipeline", "ERROR") as logs:
            TicketPipeline(cat).check_credentials()
        self.assertIn("credentials REJECTED: categorizer · primary anthropic:cheap -> "
                      "the provider answered HTTP 401", "\n".join(logs.output))


if __name__ == "__main__":
    unittest.main()
