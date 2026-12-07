"""Métricas por request (src/llm/metrics/result.jsonl): un registro por cada complete() o stream()."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from llm.client import client as lc  # noqa: E402
from llm.metrics import PROJECT_ROOT, JsonlMetricsWriter, metrics_from_settings, resolve_metrics_path  # noqa: E402
from test_llm_conector import capture_cli_logs, CATEGORIA_OK, FakeProvider, ManualClock, make_client, ok  # noqa: E402


def client(*providers, **kw):
    records = []
    c = make_client(*providers, metrics=records.append, **kw)
    return c, records


def rate_limited(after=None):
    return lc.RateLimitError("429", status_code=429, retry_after_s=after)


class RecordTests(unittest.TestCase):
    def test_success_fields(self):
        c, records = client(FakeProvider("a", script=[ok()]))
        r = c.complete("hi")
        (m,) = records
        self.assertRegex(m["timestamp"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$")
        self.assertEqual(len(m["request_id"]), 32)
        self.assertEqual((m["kind"], m["status"], m["provider"], m["model"]), ("complete", "ok", "a", "cheap"))
        self.assertEqual(m["tokens"], {"prompt": 1000, "completion": 500, "total": 1500})
        self.assertAlmostEqual(m["cost_usd"], r.cost_usd)
        self.assertIsInstance(m["latency_s"], float)
        self.assertEqual((m["providers_tried"], m["fallback"], m["attempts_total"], m["retries"]),
                         (["a"], False, 1, 0))
        self.assertEqual((m["circuit_opened"], m["skipped"], m["error"]), ([], [], None))
        self.assertEqual(m["attempts"][0]["ok"], True)
        json.dumps(m)  # serializable

    def test_latency_in_seconds_includes_waits(self):
        clock = ManualClock()
        a = FakeProvider("a", script=[lc.ProviderUnavailableError("503", status_code=503), ok()])
        c, records = client(a, clock=clock, sleep=clock.sleep, backoff_base_s=2, backoff_max_s=2)
        with self.assertLogs("llm", "INFO"):
            c.complete("hi")
        m = records[0]
        self.assertGreaterEqual(m["latency_s"], 1.0)  # backoff con jitter: entre 1 y 2 s
        self.assertEqual(m["waited_s"], m["latency_s"])

    def test_retry_on_same_provider(self):
        a = FakeProvider("a", script=[lc.ProviderUnavailableError("503", status_code=503), ok()])
        c, records = client(a)
        with self.assertLogs("llm", "INFO"):
            c.complete("hi")
        m = records[0]
        self.assertEqual((m["attempts_total"], m["retries"], m["fallback"]), (2, 1, False))
        first, second = m["attempts"]
        self.assertEqual((first["error_type"], first["status_code"], first["decision"], first["ok"]),
                         ("ProviderUnavailableError", 503, "retry", False))
        self.assertEqual((second["attempt"], second["ok"], second["decision"]), (2, True, None))

    def test_fallback_on_429_uses_both_providers(self):
        a = FakeProvider("a", script=[rate_limited(30)])
        b = FakeProvider("b", script=[ok()])
        c, records = client(a, b)
        with self.assertLogs("llm", "WARNING"):
            c.complete("hi")
        m = records[0]
        self.assertEqual((m["provider"], m["providers_tried"], m["fallback"], m["retries"]),
                         ("b", ["a", "b"], True, 0))
        self.assertEqual([(x["provider"], x["error_type"], x["status_code"], x["decision"])
                          for x in m["attempts"]],
                         [("a", "RateLimitError", 429, "next_provider"), ("b", None, None, None)])

    def test_tokens_and_cost_sum_all_attempts(self):
        a = FakeProvider("a", script=[ok("no es json")])  # se factura aunque no sirva
        b = FakeProvider("b", script=[ok()])
        c, records = client(a, b)
        with self.assertLogs("llm", "WARNING"):
            r = c.complete("hi")
        m = records[0]
        self.assertEqual(m["tokens"], {"prompt": 2000, "completion": 1000, "total": 3000})
        self.assertAlmostEqual(m["cost_usd"], c.spent_usd)
        self.assertGreater(m["cost_usd"], r.cost_usd)
        self.assertEqual(m["attempts"][0]["error_type"], "InvalidJSONResponseError")

    def test_circuit_opens_and_next_request_skips_it(self):
        a = FakeProvider("a", script=[lc.ProviderUnavailableError("503", status_code=503)] * 3)
        b = FakeProvider("b", script=[ok(), ok()])
        c, records = client(a, b, circuit_failure_threshold=3, max_retries=2)
        with self.assertLogs("llm", "INFO"):
            c.complete("hi")
            c.complete("hi")
        first, second = records
        self.assertEqual(first["circuit_opened"], ["a"])
        self.assertEqual(first["circuits"]["a"], {"before": "closed", "after": "open"})
        self.assertEqual((first["attempts_total"], first["retries"], first["providers_tried"]), (4, 2, ["a", "b"]))
        self.assertEqual(second["circuit_opened"], [])
        self.assertEqual(second["providers_tried"], ["b"])
        self.assertEqual(second["fallback"], True)
        self.assertEqual([(s["provider"], s["reason"], s["error_type"]) for s in second["skipped"]],
                         [("a", "circuit_open", "CircuitOpenError")])

    def test_rate_limit_wait_is_reported(self):
        clock = ManualClock()
        a = FakeProvider("a", script=[rate_limited(1), ok()])
        b = FakeProvider("b", script=[rate_limited(3)])
        c, records = client(a, b, clock=clock, sleep=clock.sleep)
        with self.assertLogs("llm", "INFO"):
            c.complete("hi")
        m = records[0]
        self.assertEqual((m["provider"], m["rate_limit_waits"], m["waited_s"]), ("a", 1, 1.0))
        self.assertEqual([x["provider"] for x in m["attempts"]], ["a", "b", "a"])
        self.assertEqual(m["retries"], 1)

    def test_error_request(self):
        c, records = client(FakeProvider("a", script=[lc.AuthError("key", status_code=401)]),
                            FakeProvider("b", script=[lc.AuthError("key", status_code=401)]))
        with self.assertLogs("llm", "WARNING"), self.assertRaises(lc.AllProvidersFailedError):
            c.complete("hi")
        m = records[0]
        self.assertEqual((m["status"], m["provider"], m["error"]["type"]), ("error", None, "AllProvidersFailedError"))
        self.assertEqual([x["status_code"] for x in m["attempts"]], [401, 401])
        self.assertEqual(m["tokens"]["total"], 0)

    def test_budget_skip(self):
        c, records = client(FakeProvider("a"), budget_usd=0.0)
        with self.assertLogs("llm", "WARNING"), self.assertRaises(lc.LLMError):
            c.complete("hi")
        self.assertEqual([s["reason"] for s in records[0]["skipped"]], ["budget", "budget"])
        self.assertEqual(records[0]["attempts_total"], 0)

    def test_missing_variables_is_logged_as_error(self):
        c, records = client(FakeProvider("a"), system_prompt="Hola {empresa}")
        with self.assertRaises(lc.PromptVariablesError):
            c.complete("hi")
        self.assertEqual((records[0]["status"], records[0]["error"]["type"]), ("error", "PromptVariablesError"))

    def test_one_record_per_request(self):
        c, records = client(FakeProvider("a", script=[ok(), ok(), ok()]))
        for _ in range(3):
            c.complete("hi")
        self.assertEqual(len(records), 3)
        self.assertEqual(len({m["request_id"] for m in records}), 3)
        self.assertTrue(all(m["attempts_total"] == 1 for m in records))

    def test_sink_failure_does_not_break_request(self):
        def broken(record):
            raise OSError("disco lleno")

        c = make_client(FakeProvider("a", script=[ok()]), metrics=broken)
        with self.assertLogs("llm", "ERROR"):
            self.assertEqual(c.complete("hi").provider, "a")

    def test_without_sink_nothing_is_built(self):
        c = make_client(FakeProvider("a", script=[ok()]))
        self.assertIsNone(c.metrics)
        c.complete("hi")


class StreamRecordTests(unittest.TestCase):
    def test_stream_ok(self):
        c, records = client(FakeProvider("a", script=[["ho", "la"]]))
        s = c.stream("hi")
        self.assertEqual(records, [])  # todavía no se hizo el request
        self.assertEqual("".join(s), "hola")
        self.assertEqual((records[0]["kind"], records[0]["status"], records[0]["provider"]), ("stream", "ok", "a"))

    def test_stream_cancelled(self):
        c, records = client(FakeProvider("a", script=[["ho", "la", "!"]]))
        s = c.stream("hi")
        with self.assertLogs("llm", "WARNING"):
            for _ in s:
                break
        m = records[0]
        self.assertEqual(m["status"], "cancelled")
        self.assertEqual(m["attempts"][0]["error_type"], "Cancelled")
        self.assertGreater(m["cost_usd"], 0)

    def test_stream_cut_after_first_fragment(self):
        c, records = client(FakeProvider("a", script=[["Ho", lc.ProviderUnavailableError("corte")]]))
        with self.assertLogs("llm", "WARNING"), self.assertRaises(lc.ProviderUnavailableError):
            list(c.stream("hi"))
        m = records[0]
        self.assertEqual((m["status"], m["error"]["type"]), ("error", "ProviderUnavailableError"))
        self.assertEqual(m["attempts"][0]["error_type"], "ProviderUnavailableError")


class WriterTests(unittest.TestCase):
    def test_appends_one_line_per_record_and_creates_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub" / "metrics.jsonl"
            w = JsonlMetricsWriter(path, source="cli")
            w({"timestamp": "t1", "a": 1})
            w({"timestamp": "t2", "a": "ñ"})
            lines = path.read_text(encoding="utf-8").splitlines()
        self.assertEqual([json.loads(x) for x in lines],
                         [{"timestamp": "t1", "source": "cli", "a": 1}, {"timestamp": "t2", "source": "cli", "a": "ñ"}])
        self.assertIn("ñ", lines[1])

    def test_relative_paths_are_relative_to_project(self):
        self.assertEqual(resolve_metrics_path("src/llm/metrics/result.jsonl"), PROJECT_ROOT / "src" / "llm" / "metrics" / "result.jsonl")
        self.assertEqual(resolve_metrics_path("/tmp/x.jsonl"), Path("/tmp/x.jsonl"))

    def test_from_settings_values(self):
        for value in (None, "", "off", "OFF", "none", "false", "0"):
            with self.subTest(value=value):
                self.assertIsNone(metrics_from_settings(value))
        w = metrics_from_settings(" data/m.jsonl ", source="eval")
        self.assertEqual((w.path, w.source), (PROJECT_ROOT / "data" / "m.jsonl", "eval"))

    def test_client_from_settings_writes_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.jsonl"
            c = lc.LLMClient.from_settings({"LLM_METRICS_FILE": str(path), "LLM_PRIMARY_PROVIDER": "anthropic",
                                            "LLM_SECONDARY_PROVIDER": "openai", "LLM_SYSTEM_PROMPT_FILE": "default.md"},
                                           source="cli")
            self.assertEqual((c.metrics.path, c.metrics.source), (path, "cli"))
            self.assertIsNone(lc.LLMClient.from_settings({"LLM_SYSTEM_PROMPT_FILE": "default.md"}).metrics)


class CLIMetricsTests(unittest.TestCase):
    def test_cli_enables_metrics_by_default(self):
        import io
        import os
        from contextlib import redirect_stdout
        from unittest import mock

        import main as cli
        fake = make_client(FakeProvider("a", script=[ok(CATEGORIA_OK)]))
        env = {k: v for k, v in os.environ.items() if k != "LLM_METRICS_FILE"}
        rows = []
        # El pipeline escribe la fila: se reemplaza el writer para no tocar el src/llm/metrics/result.jsonl real.
        with mock.patch.object(cli.LLMClient, "from_settings", return_value=fake) as fs, \
                mock.patch.object(cli.InputSanitizer, "from_settings", return_value=cli.InputSanitizer()), \
                mock.patch.object(cli.ResponseJudge, "from_settings", return_value=cli.ResponseJudge()), \
                mock.patch("llm.pipeline.metrics_from_settings", return_value=rows.append) as mfs, \
                mock.patch.dict("os.environ", env, clear=True), mock.patch.object(cli.logging, "basicConfig"), \
                redirect_stdout(io.StringIO()), capture_cli_logs(io.StringIO()):
            self.assertEqual(cli.main(["pregunta", "--env-file", "/no/existe/.env", "--var", "prioridad=alta"]), 0)
        settings, kwargs = fs.call_args.args[0], fs.call_args.kwargs
        self.assertEqual(settings["LLM_METRICS_FILE"], "src/llm/metrics/result.jsonl")
        self.assertEqual(kwargs, {"source": "cli"})
        self.assertEqual(mfs.call_args.args, ("src/llm/metrics/result.jsonl", "cli"))
        self.assertEqual(len(rows), 1)  # una sola fila por request
        self.assertEqual((rows[0]["status"], rows[0]["model"]), ("ok", "cheap"))


if __name__ == "__main__":
    unittest.main()
