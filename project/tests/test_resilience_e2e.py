"""Pruebas de resiliencia de punta a punta: LLMClient + SDKs reales + servidor falso local.

No usan API keys ni gastan dinero. Requieren los SDKs `openai` y `anthropic`
instalados; si no están, se saltean.

Ejecutar desde project/:
    python3 -m unittest tests.test_resilience_e2e -v
"""

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fake_llm_server import ANTHROPIC, OPENAI, FakeLLMServer  # noqa: E402
from llm.client import client as lc  # noqa: E402

try:
    import anthropic  # noqa: F401
    import openai  # noqa: F401
    SDKS_OK = True
except ImportError:  # también cubre un SDK instalado para otra arquitectura
    SDKS_OK = False


@unittest.skipUnless(SDKS_OK, "requiere los SDKs openai y anthropic instalados")
class ResilienceE2ETests(unittest.TestCase):
    """Primario: Anthropic. Secundario: OpenAI. Ambos apuntan al servidor falso."""

    def setUp(self):
        self.server = FakeLLMServer(hang_s=1.0).start()
        self.addCleanup(self.server.stop)
        # El SDK de Anthropic toma la URL de esta variable de entorno.
        env = mock.patch.dict(os.environ, {"ANTHROPIC_BASE_URL": self.server.url})
        env.start()
        self.addCleanup(env.stop)

    def client(self, **settings):
        base = {
            "LLM_PRIMARY_PROVIDER": "anthropic", "LLM_SECONDARY_PROVIDER": "openai",
            "ANTHROPIC_API_KEY": "test", "OPENAI_API_KEY": "test",
            "OPENAI_BASE_URL": f"{self.server.url}/v1",
            "ANTHROPIC_TIMEOUT_S": "2", "OPENAI_TIMEOUT_S": "2",
            "LLM_BACKOFF_BASE_S": "0.05", "LLM_BACKOFF_MAX_S": "3",
            "LLM_CB_OPEN_S": "0.5", "LLM_SYSTEM_PROMPT_FILE": "default.md",
        }
        return lc.LLMClient.from_settings({**base, **settings})

    def circuit(self, client, provider):
        return client.summary()["providers"][provider]["circuit"]

    # -- camino feliz -------------------------------------------------------------
    def test_ok_responde_el_primario(self):
        r = self.client().complete("hola")
        self.assertEqual((r.provider, r.data), ("anthropic", {"respuesta": "de anthropic"}))
        self.assertEqual(self.server.calls(OPENAI), 0)

    # -- respuesta JSON -------------------------------------------------------------
    def test_openai_recibe_response_format_json_object(self):
        r = self.client(LLM_PRIMARY_PROVIDER="openai", LLM_SECONDARY_PROVIDER="anthropic").complete("hola")
        self.assertEqual(r.data, {"respuesta": "de openai"})
        self.assertEqual(self.server.last(OPENAI)["response_format"], {"type": "json_object"})

    def test_anthropic_no_recibe_response_format(self):
        self.client().complete("hola")
        self.assertIsNone(self.server.last(ANTHROPIC)["response_format"])

    def test_json_invalido_pasa_al_siguiente_proveedor(self):
        self.server.script(ANTHROPIC, "badjson")
        c = self.client()
        r = c.complete("hola")
        self.assertEqual((r.provider, r.data), ("openai", {"respuesta": "de openai"}))
        self.assertEqual(self.server.calls(ANTHROPIC), 1)  # no se reintenta en el mismo
        self.assertGreater(c.summary()["providers"]["anthropic"]["cost_usd"], 0)  # se cobra igual

    def test_json_invalido_en_todos(self):
        self.server.script(ANTHROPIC, "badjson")
        self.server.script(OPENAI, "badjson")
        with self.assertRaises(lc.AllProvidersFailedError) as cm:
            self.client().complete("hola")
        self.assertTrue(all(isinstance(e, lc.InvalidJSONResponseError) for e in cm.exception.errors))

    def test_stream_no_pide_ni_valida_json(self):
        s = self.client(LLM_PRIMARY_PROVIDER="openai", LLM_SECONDARY_PROVIDER="anthropic").stream("hola")
        self.assertEqual("".join(s), "respuesta de openai")
        self.assertIsNone(s.response.data)
        self.assertIsNone(self.server.last(OPENAI)["response_format"])

    def test_stream_ok_entrega_fragmentos(self):
        s = self.client().stream("hola")
        self.assertEqual(list(s), ["respuesta ", "de anthropic"])
        self.assertEqual(s.response.usage.output_tokens, 2)

    # -- 429 ----------------------------------------------------------------------
    def test_429_cambia_de_proveedor_sin_esperar(self):
        self.server.script(ANTHROPIC, "429:5")
        start = time.monotonic()
        r = self.client().complete("hola")
        self.assertEqual(r.provider, "openai")
        self.assertLess(time.monotonic() - start, 1)
        self.assertEqual(self.server.calls(ANTHROPIC), 1)

    def test_429_en_ambos_espera_el_retry_after_mas_corto(self):
        self.server.script(ANTHROPIC, "429:0.5", "ok")
        self.server.script(OPENAI, "429:2")
        start = time.monotonic()
        r = self.client().complete("hola")
        elapsed = time.monotonic() - start
        self.assertEqual(r.provider, "anthropic")
        self.assertGreaterEqual(elapsed, 0.5)
        self.assertLess(elapsed, 2)
        self.assertEqual((self.server.calls(ANTHROPIC), self.server.calls(OPENAI)), (2, 1))

    def test_429_sin_retry_after_usa_backoff_con_jitter(self):
        self.server.script(ANTHROPIC, "429", "ok")
        self.server.script(OPENAI, "429:5")  # se libera después: el primero en volver es anthropic
        start = time.monotonic()
        r = self.client(LLM_BACKOFF_BASE_S="0.4").complete("hola")
        elapsed = time.monotonic() - start
        self.assertEqual(r.provider, "anthropic")
        self.assertGreaterEqual(elapsed, 0.2)  # jitter: entre 0.2 y 0.4 s
        self.assertLess(elapsed, 2)

    def test_429_con_espera_larga_lanza_error_especifico(self):
        self.server.script(ANTHROPIC, "429:30")
        self.server.script(OPENAI, "429:60")
        start = time.monotonic()
        with self.assertRaises(lc.RetryAfterTooLongError) as cm:
            self.client().complete("hola")
        self.assertLess(time.monotonic() - start, 1)
        self.assertEqual(cm.exception.provider, "anthropic")
        self.assertGreater(cm.exception.retry_after_s, 29)

    def test_proveedor_en_espera_no_se_vuelve_a_llamar(self):
        self.server.script(ANTHROPIC, "429:30")
        c = self.client()
        self.assertEqual(c.complete("hola").provider, "openai")
        self.assertEqual(c.complete("hola").provider, "openai")
        self.assertEqual(self.server.calls(ANTHROPIC), 1)

    # -- 5xx, timeouts y red ----------------------------------------------------
    def test_5xx_reintenta_en_el_mismo_proveedor(self):
        self.server.script(ANTHROPIC, "503", "ok")
        r = self.client().complete("hola")
        self.assertEqual((r.provider, r.attempts), ("anthropic", 2))
        self.assertEqual(self.server.calls(OPENAI), 0)

    def test_5xx_seguidos_abren_el_circuito_y_cambia_de_proveedor(self):
        self.server.script(ANTHROPIC, "500", "502", "529")
        c = self.client()
        self.assertEqual(c.complete("hola").provider, "openai")
        self.assertEqual(self.circuit(c, "anthropic"), "open")
        self.assertEqual(c.complete("hola").provider, "openai")
        self.assertEqual(self.server.calls(ANTHROPIC), 3)  # con el circuito abierto no se lo llama

    def test_circuito_se_recupera_tras_pruebas_exitosas(self):
        self.server.script(ANTHROPIC, "500", "ok", "ok")
        c = self.client(LLM_CB_FAILURE_THRESHOLD="1")
        self.assertEqual(c.complete("hola").provider, "openai")
        time.sleep(0.6)  # pasa LLM_CB_OPEN_S
        self.assertEqual(c.complete("hola").provider, "anthropic")
        self.assertEqual(self.circuit(c, "anthropic"), "half_open")
        c.complete("hola")
        self.assertEqual(self.circuit(c, "anthropic"), "closed")

    def test_prueba_fallida_vuelve_a_abrir_el_circuito(self):
        self.server.script(ANTHROPIC, "500", "500")
        c = self.client(LLM_CB_FAILURE_THRESHOLD="1")
        c.complete("hola")
        time.sleep(0.6)
        self.assertEqual(c.complete("hola").provider, "openai")
        self.assertEqual((self.circuit(c, "anthropic"), self.server.calls(ANTHROPIC)), ("open", 2))

    def test_timeout_cuenta_para_el_circuito(self):
        self.server.script(ANTHROPIC, "timeout")
        c = self.client(ANTHROPIC_TIMEOUT_S="0.3", LLM_CB_FAILURE_THRESHOLD="1")
        self.assertEqual(c.complete("hola").provider, "openai")
        self.assertEqual(self.circuit(c, "anthropic"), "open")

    def test_corte_de_red_cuenta_para_el_circuito(self):
        self.server.script(ANTHROPIC, "cut")
        c = self.client(LLM_CB_FAILURE_THRESHOLD="1")
        self.assertEqual(c.complete("hola").provider, "openai")
        self.assertEqual(self.circuit(c, "anthropic"), "open")

    def test_todos_los_circuitos_abiertos(self):
        self.server.script(ANTHROPIC, "500")
        self.server.script(OPENAI, "500")
        c = self.client(LLM_CB_FAILURE_THRESHOLD="1", LLM_CB_OPEN_S="30")
        with self.assertRaises(lc.AllProvidersFailedError):
            c.complete("hola")
        with self.assertRaises(lc.CircuitOpenError) as cm:
            c.complete("hola")
        self.assertIsNotNone(cm.exception.retry_after_s)
        self.assertEqual(len(self.server.requests), 2)

    # -- streaming ----------------------------------------------------------------
    def test_stream_429_antes_del_primer_fragmento_cambia_de_proveedor(self):
        self.server.script(ANTHROPIC, "429:5")
        s = self.client().stream("hola")
        self.assertEqual("".join(s), "respuesta de openai")
        self.assertEqual(s.response.provider, "openai")

    def test_stream_corte_a_mitad_no_cambia_de_proveedor(self):
        self.server.script(ANTHROPIC, "cut")
        s = self.client().stream("hola")
        with self.assertRaises(lc.ProviderUnavailableError):
            list(s)
        self.assertEqual(s.text, "respuesta ")
        self.assertEqual(self.server.calls(OPENAI), 0)

    def test_stream_corte_de_openai_a_mitad(self):
        self.server.script(OPENAI, "cut")
        s = self.client(LLM_PRIMARY_PROVIDER="openai", LLM_SECONDARY_PROVIDER="anthropic").stream("hola")
        with self.assertRaises(lc.ProviderUnavailableError):
            list(s)
        self.assertEqual(s.text, "respuesta ")

    # -- template de sistema --------------------------------------------------------
    def test_template_y_variables_llegan_como_system(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "v.py").write_text('TEMPLATE = "Soporte de {empresa}"', encoding="utf-8")
            with mock.patch("config.config.PROMPTS_DIR", Path(tmp)):
                c = self.client(LLM_SYSTEM_PROMPT_FILE="v.py")
        c.complete("mi ticket", variables={"empresa": "TicketFlow"})
        request = self.server.last(ANTHROPIC)
        self.assertEqual((request["system"], request["user"]), ("Soporte de TicketFlow", "mi ticket"))

    def test_variables_faltantes_no_llaman_a_ningun_proveedor(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "v.py").write_text('TEMPLATE = "Soporte de {empresa}"', encoding="utf-8")
            with mock.patch("config.config.PROMPTS_DIR", Path(tmp)):
                c = self.client(LLM_SYSTEM_PROMPT_FILE="v.py")
        with self.assertRaises(lc.PromptVariablesError):
            c.complete("mi ticket")
        self.assertEqual(self.server.requests, [])


if __name__ == "__main__":
    unittest.main()
