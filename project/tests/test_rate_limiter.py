"""Límite de requests del propio cliente (LLM_RATE_LIMIT_*)."""

import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from llm.client import client as lc  # noqa: E402
from llm.client.rate_limiter import RequestRateLimiter  # noqa: E402
from test_llm_conector import FakeProvider, ManualClock, make_client, ok  # noqa: E402


class LimiterTests(unittest.TestCase):
    def setUp(self):
        self.clock = ManualClock()

    def test_burst_then_reject_with_retry_after(self):
        rl = RequestRateLimiter(per_minute=60, burst=3, clock=self.clock)
        self.assertEqual([rl.acquire() for _ in range(3)], [0.0, 0.0, 0.0])
        with self.assertRaises(lc.RequestRateLimitedError) as cm:
            rl.acquire()
        self.assertAlmostEqual(cm.exception.retry_after_s, 1.0)  # 60/min = 1 por segundo
        self.assertTrue(cm.exception.retryable)
        self.assertNotIsInstance(cm.exception, lc.RateLimitError)  # no es un 429 de proveedor

    def test_refills_over_time_up_to_burst(self):
        rl = RequestRateLimiter(per_minute=60, burst=2, clock=self.clock)
        rl.acquire(), rl.acquire()
        self.clock.now += 1
        self.assertEqual(rl.acquire(), 0.0)
        self.clock.now += 3600  # mucho tiempo sin usar: no acumula más que la ráfaga
        self.assertEqual([rl.acquire(), rl.acquire()], [0.0, 0.0])
        with self.assertRaises(lc.RequestRateLimitedError):
            rl.acquire()

    def test_rejected_requests_do_not_consume(self):
        rl = RequestRateLimiter(per_minute=60, burst=1, clock=self.clock)
        rl.acquire()
        for _ in range(5):
            with self.assertRaises(lc.RequestRateLimitedError):
                rl.acquire()
        self.clock.now += 1
        self.assertEqual(rl.acquire(), 0.0)

    def test_waits_when_within_max_wait_and_queues(self):
        rl = RequestRateLimiter(per_minute=60, burst=1, max_wait_s=2.5, clock=self.clock)
        self.assertEqual(rl.acquire(), 0.0)
        self.assertAlmostEqual(rl.acquire(), 1.0)
        self.assertAlmostEqual(rl.acquire(), 2.0)  # hace fila detrás del anterior
        with self.assertRaises(lc.RequestRateLimitedError):
            rl.acquire()  # tendría que esperar 3 s > 2.5 s

    def test_invalid_config(self):
        for kw in ({"per_minute": 0, "burst": 1}, {"per_minute": -1, "burst": 1},
                   {"per_minute": 1, "burst": 0}, {"per_minute": 1, "burst": 1, "max_wait_s": -1}):
            with self.subTest(kw=kw), self.assertRaises(lc.ConfigError):
                RequestRateLimiter(**kw)

    def test_thread_safe(self):
        rl = RequestRateLimiter(per_minute=1, burst=50)
        allowed, lock = [], threading.Lock()

        def worker():
            for _ in range(20):
                try:
                    rl.acquire()
                    with lock:
                        allowed.append(1)
                except lc.RequestRateLimitedError:
                    pass

        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(allowed), 50)


class ClientLimitTests(unittest.TestCase):
    def client(self, script, **kw):
        clock = ManualClock()
        records = []
        a = FakeProvider("a", script=script)
        c = make_client(a, clock=clock, sleep=clock.sleep, metrics=records.append, **kw)
        return c, a, clock, records

    def test_rejects_before_calling_any_provider(self):
        c, a, _, records = self.client([ok()] * 5, rate_limit_per_minute=60, rate_limit_burst=2)
        c.complete("1"), c.complete("2")
        with self.assertLogs("llm", "WARNING"), self.assertRaises(lc.RequestRateLimitedError) as cm:
            c.complete("3")
        self.assertEqual(a.calls, 2)
        self.assertAlmostEqual(cm.exception.retry_after_s, 1.0)
        m = records[-1]
        self.assertEqual((m["status"], m["error"]["type"], m["attempts_total"], m["cost_usd"]),
                         ("error", "RequestRateLimitedError", 0, 0))

    def test_waits_when_configured(self):
        c, a, clock, records = self.client([ok()] * 3, rate_limit_per_minute=60, rate_limit_burst=1,
                                           rate_limit_max_wait_s=5)
        with self.assertLogs("llm", "INFO"):
            for _ in range(3):
                c.complete("hi")
        self.assertEqual((a.calls, clock.sleeps), (3, [1.0, 1.0]))
        self.assertEqual(records[-1]["waited_s"], 1.0)

    def test_stream_is_limited_too(self):
        c, a, _, _ = self.client([["a"], ["b"]], rate_limit_per_minute=60, rate_limit_burst=1)
        self.assertEqual("".join(c.stream("1")), "a")
        s = c.stream("2")  # el límite se aplica al empezar a recorrerlo
        with self.assertLogs("llm", "WARNING"), self.assertRaises(lc.RequestRateLimitedError):
            list(s)
        self.assertEqual(a.calls, 1)

    def test_limit_counts_requests_not_retries(self):
        script = [lc.ProviderUnavailableError("503"), lc.ProviderUnavailableError("503"), ok()]
        c, a, _, _ = self.client(script, rate_limit_per_minute=60, rate_limit_burst=1)
        with self.assertLogs("llm", "INFO"):
            c.complete("hi")
        self.assertEqual(a.calls, 3)

    def test_no_limit_by_default_in_constructor(self):
        c, a, _, _ = self.client([ok()] * 20)
        self.assertIsNone(c.rate_limiter)
        for _ in range(20):
            c.complete("hi")


class SettingsTests(unittest.TestCase):
    BASE = {"LLM_SYSTEM_PROMPT_FILE": "default.md"}

    def build(self, **env):
        return lc.LLMClient.from_settings({**self.BASE, **env})

    def test_enabled_by_default(self):
        rl = self.build().rate_limiter
        self.assertEqual((rl.per_minute, rl.burst, rl.max_wait_s), (60, 10, 0))

    def test_configurable(self):
        rl = self.build(LLM_RATE_LIMIT_RPM="30", LLM_RATE_LIMIT_BURST="3", LLM_RATE_LIMIT_MAX_WAIT_S="2.5").rate_limiter
        self.assertEqual((rl.per_minute, rl.burst, rl.max_wait_s), (30, 3, 2.5))

    def test_off_disables_with_warning(self):
        with self.assertLogs("llm", "WARNING"):
            self.assertIsNone(self.build(LLM_RATE_LIMIT_RPM="off").rate_limiter)

    def test_invalid_values_fail_at_startup(self):
        for env in ({"LLM_RATE_LIMIT_RPM": "0"}, {"LLM_RATE_LIMIT_RPM": "-5"}, {"LLM_RATE_LIMIT_RPM": "mucho"},
                    {"LLM_RATE_LIMIT_RPM": "nan"}, {"LLM_RATE_LIMIT_BURST": "0"},
                    {"LLM_RATE_LIMIT_MAX_WAIT_S": "-1"}):
            with self.subTest(env=env), self.assertRaises(lc.ConfigError):
                self.build(**env)


if __name__ == "__main__":
    unittest.main()
