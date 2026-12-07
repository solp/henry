"""TicketPipeline: salida de cada request y su fila en src/llm/metrics/result.jsonl."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from llm.client import client as lc  # noqa: E402
from llm.guardrails.judge import ResponseJudge  # noqa: E402
from llm.guardrails.sanitizer import InputSanitizer  # noqa: E402
from llm.pipeline import REJECTION_MESSAGE, TicketPipeline  # noqa: E402
from test_judge import judge, juicio, salida  # noqa: E402
from test_llm_conector import FakeProvider, make_client, ok, respuesta_json  # noqa: E402
from test_sanitizer import evaluacion, guard_client  # noqa: E402

TEMPLATE = "{empresa} | {prioridad} | {categorias}"
VARIABLES = {"empresa": "ACME", "prioridad": "alta", "categorias": ["billing", "technical", "account", "other"]}
OUTPUT_KEYS = ["answer", "confidence", "category", "actions", "model", "latency_s", "cost_usd", "fallback",
               "error", "rejected"]


def categorizer(*script, secondary=None):
    return make_client(FakeProvider("a", script=list(script)), secondary, system_prompt=TEMPLATE)


def run(client, sanitizer=None, judge_=None, ticket="me cobraron dos veces"):
    rows = []
    p = TicketPipeline(client, sanitizer, judge_, metrics=rows.append)
    result = p.run(ticket, VARIABLES)
    assert len(rows) == 1, "tiene que escribir una sola fila por request"
    assert rows[0] is result.metrics
    return result


class OutputTests(unittest.TestCase):
    def test_ok_without_guard_or_judge(self):
        r = run(categorizer(ok(respuesta_json("billing"))))
        self.assertEqual(r.status, "ok")
        self.assertEqual(list(r.output), OUTPUT_KEYS)  # sin juez de seguridad: sin unsafe_output
        o = r.output
        self.assertEqual((o["category"], o["confidence"], o["model"], o["cost_usd"], o["fallback"]),
                         ("billing", 0.9, "cheap", 0.002, None))
        self.assertEqual((o["error"], o["rejected"]), (None, None))
        self.assertIsInstance(o["latency_s"], float)

    def test_fallback_when_a_provider_fails(self):
        r = run(categorizer(lc.AuthError("key"), secondary=FakeProvider("b", script=[ok(respuesta_json())])))
        self.assertEqual((r.status, r.metrics["provider"]), ("ok", "b"))
        # La salida dice de qué modelo a cuál cambió y por qué.
        self.assertEqual(r.output["fallback"], {
            "from": "a:cheap", "to": "b:cheap", "reason": "AuthError",
            "message": "fallback triggered: model changed from a:cheap to b:cheap (AuthError)"})
        c = r.metrics["categorizer"]
        self.assertEqual((c["error"], c["fallback"], c["fallback_from"], c["fallback_to"], c["fallback_reason"]),
                         (True, True, "a:cheap", "b:cheap", "AuthError"))

    def test_fallback_without_answer_says_no_model_answered(self):
        r = run(categorizer(lc.AuthError("key"), secondary=FakeProvider("b", script=[lc.AuthError("key")])))
        self.assertEqual(r.status, "error")
        self.assertEqual((r.output["fallback"]["from"], r.output["fallback"]["to"]), ("a:cheap", None))
        self.assertIn("a:cheap failed and no other model answered", r.output["fallback"]["message"])

    def test_total_cost_includes_every_llm(self):
        guard, _ = guard_client(evaluacion())
        j, _, _ = judge([juicio(0.8)], safety=[salida()])
        r = run(categorizer(ok(respuesta_json())), InputSanitizer(guard), j)
        # categorizador + evaluador + juez (confianza) + juez (seguridad): $0.002 cada uno
        self.assertAlmostEqual(r.output["cost_usd"], 0.008)
        self.assertEqual(r.output["confidence"], 0.8)            # la del juez
        self.assertEqual(r.output["unsafe_output"], False)

    def test_judge_low_confidence_needs_review(self):
        j, _, _ = judge([juicio(0.3)])
        r = run(categorizer(ok(respuesta_json())), judge_=j)
        self.assertEqual((r.status, r.output["confidence"], r.output["answer"] is not None), ("needs_review", 0.3, True))


class ErrorAndRejectionTests(unittest.TestCase):
    def test_categorizer_error(self):
        r = run(categorizer(lc.AuthError("a"), secondary=FakeProvider("b", script=[lc.AuthError("b")])))
        self.assertEqual(r.status, "error")
        self.assertEqual((r.output["error"]["llm"], r.output["error"]["type"]), ("categorizer", "AllProvidersFailedError"))
        self.assertIsNone(r.output["answer"])
        self.assertTrue(r.metrics["categorizer"]["error"])

    def test_evaluator_error(self):
        guard = make_client(FakeProvider("g", script=[lc.AuthError("g")]), FakeProvider("h", script=[lc.AuthError("h")]))
        c = categorizer()
        r = run(c, InputSanitizer(guard))
        self.assertEqual((r.status, r.output["error"]["llm"]), ("error", "evaluator"))
        self.assertIsNone(r.metrics["categorizer"])       # no se llegó a llamar
        self.assertEqual(c.primary.calls, 0)

    def test_judge_errors(self):
        broken = lambda: make_client(FakeProvider("x", script=[lc.AuthError("x")]),  # noqa: E731
                                     FakeProvider("y", script=[lc.AuthError("y")]))
        for judge_, llm in ((ResponseJudge(broken()), "judge"),
                            (ResponseJudge(broken(), broken()), "judge_safety")):
            with self.subTest(llm=llm):
                r = run(categorizer(ok(respuesta_json())), judge_=judge_)
                self.assertEqual((r.status, r.output["error"]["llm"]), ("error", llm))

    def test_rejected_by(self):
        guard, _ = guard_client(evaluacion(True, "hate", hate=0.9))
        unsafe_judge, _, _ = judge([juicio()], safety=[salida(True, "refund_promise", refund_promise=0.9)])
        local_judge, _, _ = judge([juicio()], safety=[])
        cases = [
            ("sanitizer_local", dict(ticket="hay una bomba"), categorizer()),
            ("evaluator_llm", dict(sanitizer=InputSanitizer(guard)), categorizer()),
            ("judge_local", dict(judge_=local_judge), categorizer(ok(respuesta_json(answer="No sea idiota")))),
            ("judge_llm", dict(judge_=unsafe_judge), categorizer(ok(respuesta_json()))),
        ]
        for by, kw, client in cases:
            with self.subTest(by=by):
                r = run(client, **kw)
                self.assertEqual((r.status, r.output["rejected"]["by"], r.rejected_by), ("rejected", by, by))
                self.assertTrue(r.output["rejected"]["reason"])
                self.assertIsNone(r.output["error"])
                if by.startswith("judge"):  # la respuesta insegura no se devuelve
                    self.assertEqual((r.output["actions"], r.output["unsafe_output"]), (None, True))
                # siempre: un mensaje seguro como answer, y el motivo en `rejected`
                self.assertEqual(r.output["answer"], REJECTION_MESSAGE)


class MetricsRowTests(unittest.TestCase):
    def test_row_with_everything(self):
        guard, _ = guard_client(evaluacion())
        j, _, _ = judge([juicio(0.75)], safety=[salida()])
        r = run(categorizer(ok(respuesta_json(), i=1000, o=500)), InputSanitizer(guard), j)
        m = r.metrics
        self.assertTrue(m["timestamp"].endswith("Z"))
        self.assertEqual((m["status"], m["model"]), ("ok", "cheap"))
        self.assertEqual(set(m["latency_s"]), {"total", "categorizer", "evaluator", "judge"})
        self.assertTrue(all(isinstance(v, float) for v in m["latency_s"].values()))
        # costo del categorizador desglosado: 1000 in x $1/M + 500 out x $2/M
        self.assertEqual(m["categorizer"]["cost_usd"], {"prompt": 0.001, "completion": 0.001, "total": 0.002})
        self.assertEqual(m["categorizer"]["tokens"], {"prompt": 1000, "completion": 500, "total": 1500})
        self.assertEqual(m["cost_usd"], {"total": 0.008, "categorizer": 0.002, "evaluator": 0.002, "judge": 0.004})
        self.assertEqual(m["confidence"], {"categorizer": 0.9, "judge": 0.75})
        self.assertEqual(set(m["calls"]), {"categorizer", "evaluator", "judge", "judge_safety"})
        self.assertEqual(m["calls"]["categorizer"]["attempts_total"], 1)  # detalle por LLM

    def test_row_without_guard_or_judge(self):
        m = run(categorizer(ok(respuesta_json()))).metrics
        self.assertEqual((m["latency_s"]["evaluator"], m["latency_s"]["judge"]), (None, None))
        self.assertEqual((m["cost_usd"]["evaluator"], m["cost_usd"]["judge"]), (None, None))
        self.assertEqual(m["confidence"], {"categorizer": 0.9, "judge": None})
        self.assertEqual(set(m["calls"]), {"categorizer"})

    def test_rejection_and_error_in_row(self):
        m = run(categorizer(), ticket="hay una bomba").metrics
        self.assertEqual((m["status"], m["rejected"]["by"], m["model"], m["categorizer"]), ("rejected", "sanitizer_local", None, None))
        self.assertEqual(m["cost_usd"]["total"], 0.0)

    def test_llms_do_not_write_their_own_rows(self):
        c = categorizer(ok(respuesta_json()))
        own = []
        c.metrics = own.append
        rows = []
        TicketPipeline(c, metrics=rows.append).run("hola", VARIABLES)
        self.assertEqual((len(own), len(rows)), (0, 1))  # el pipeline reemplaza el destino

    def test_broken_writer_does_not_break_the_request(self):
        def broken(row):
            raise OSError("disco lleno")
        p = TicketPipeline(categorizer(ok(respuesta_json())), metrics=broken)
        with self.assertLogs("llm", "ERROR"):
            self.assertEqual(p.run("hola", VARIABLES).status, "ok")


class CostBreakdownTests(unittest.TestCase):
    def test_client_record_has_prompt_and_completion_cost(self):
        rows = []
        c = make_client(FakeProvider("a", script=[ok(i=2000, o=1000)]), metrics=rows.append)
        c.complete("hi")
        self.assertEqual(rows[0]["cost_usd_breakdown"], {"prompt": 0.002, "completion": 0.002, "total": 0.004})


if __name__ == "__main__":
    unittest.main()


class OptionsTests(unittest.TestCase):
    """max_tokens y temperatura de cada LLM, desde la config."""

    class Spy(FakeProvider):
        def complete(self, prompt, *, system, max_tokens, temperature):
            self.options = (max_tokens, temperature)
            return super().complete(prompt, system=system, max_tokens=max_tokens, temperature=temperature)

    def test_categorizer_options_from_settings(self):
        from llm.pipeline import categorizer_options
        self.assertEqual(categorizer_options({}), {"max_tokens": 1024, "temperature": None})
        self.assertEqual(categorizer_options({"LLM_MAX_TOKENS": "300", "LLM_TEMPERATURE": "0.2"}),
                         {"max_tokens": 300, "temperature": 0.2})
        self.assertEqual(categorizer_options({"LLM_TEMPERATURE": "default"})["temperature"], None)
        for env in ({"LLM_MAX_TOKENS": "0"}, {"LLM_MAX_TOKENS": "mil"}, {"LLM_TEMPERATURE": "3"},
                    {"LLM_TEMPERATURE": "-0.1"}, {"LLM_TEMPERATURE": "tibia"}):
            with self.subTest(env=env), self.assertRaises(lc.ConfigError):
                categorizer_options(env)

    def test_each_llm_gets_its_own_options(self):
        from test_judge import CONFIDENCE_PROMPT
        from test_sanitizer import GUARD_PROMPT
        cat = self.Spy("a", script=[ok(respuesta_json())])
        guard = self.Spy("g", script=[ok(evaluacion())])
        jud = self.Spy("j", script=[ok(juicio())])
        p = TicketPipeline(make_client(cat, system_prompt=TEMPLATE),
                           InputSanitizer(make_client(guard, system_prompt=GUARD_PROMPT), max_tokens=111, temperature=0.0),
                           ResponseJudge(make_client(jud, system_prompt=CONFIDENCE_PROMPT), max_tokens=222, temperature=0.5),
                           max_tokens=333, temperature=0.7)
        self.assertEqual(p.run("hola", VARIABLES).status, "ok")
        self.assertEqual((cat.options, guard.options, jud.options), ((333, 0.7), (111, 0.0), (222, 0.5)))

    def test_run_max_tokens_overrides(self):
        cat = self.Spy("a", script=[ok(respuesta_json())])
        TicketPipeline(make_client(cat, system_prompt=TEMPLATE), max_tokens=333).run("hola", VARIABLES, max_tokens=50)
        self.assertEqual(cat.options, (50, None))

    def test_guard_and_judge_options_from_settings(self):
        from test_judge import SettingsTests as JudgeSettings
        from test_sanitizer import SettingsTests as GuardSettings
        s = InputSanitizer.from_settings({**GuardSettings.BASE, "LLM_GUARD_MAX_TOKENS": "150", "LLM_GUARD_TEMPERATURE": "0.1"})
        self.assertEqual((s.max_tokens, s.temperature), (150, 0.1))
        j = ResponseJudge.from_settings({**JudgeSettings.JUDGE, "LLM_JUDGE_MAX_TOKENS": "500"})
        self.assertEqual((j.max_tokens, j.temperature), (500, 0.0))
        self.assertEqual((InputSanitizer().max_tokens, ResponseJudge().max_tokens), (300, 400))  # defaults
        with self.assertRaises(lc.ConfigError):
            InputSanitizer.from_settings({**GuardSettings.BASE, "LLM_GUARD_TEMPERATURE": "5"})

    def test_context(self):
        guard, _ = guard_client()
        j, _, _ = judge(safety=[])
        p = TicketPipeline(categorizer(), InputSanitizer(guard, thresholds={"hate": 0.5}), j, max_tokens=512)
        ctx = p.context()
        self.assertEqual(ctx["categorizer"], {"models": ["a:cheap", "relleno:cheap"], "fallback": True,
                                              "max_tokens": 512, "temperature": None})
        self.assertEqual(ctx["evaluator"]["thresholds"], {"hate": 0.5})
        self.assertEqual((ctx["judge"]["safety"], ctx["judge"]["max_tokens"]), (True, 400))
        forced = TicketPipeline(categorizer()).context(provider="a")
        self.assertEqual((forced["categorizer"]["models"], forced["categorizer"]["fallback"]), (["a:cheap"], False))
        self.assertEqual((forced["evaluator"], forced["judge"]), (None, None))
