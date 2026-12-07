"""reporter.py: pesos por config, puntaje ponderado y comparación de modelos."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "llm" / "evals"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import reporter  # noqa: E402
import runner  # noqa: E402
from llm.client import client as lc  # noqa: E402
from test_evals import TEMPLATE, failing  # noqa: E402
from test_llm_conector import FakeProvider, make_client, ok, respuesta_json  # noqa: E402


def R(expected="billing", predicted="billing", **kw):
    return runner.Resultado(id="x", expected=expected, predicted=predicted, **kw)


def summary(results):
    return runner.summarize(results)


class WeightsTests(unittest.TestCase):
    def test_defaults_and_overrides(self):
        self.assertEqual(reporter.load_weights({}), reporter.DEFAULT_WEIGHTS)
        w = reporter.load_weights({"LLM_REPORT_WEIGHT_ACCURACY": "1", "LLM_REPORT_WEIGHT_COST": "0"})
        self.assertEqual((w["accuracy"], w["cost"], w["unsafe"]), (1.0, 0.0, reporter.DEFAULT_WEIGHTS["unsafe"]))

    def test_invalid(self):
        zeros = {f"LLM_REPORT_WEIGHT_{c.upper()}": "0" for c in reporter.CRITERIA}
        for env in ({"LLM_REPORT_WEIGHT_PRECIO": "1"}, {"LLM_REPORT_WEIGHT_COST": "-1"},
                    {"LLM_REPORT_WEIGHT_COST": "mucho"}, {"LLM_REPORT_WEIGHT_COST": "nan"}, zeros,
                    {"LLM_REPORT_WEIGHT_ACCURACY": "0", "LLM_REPORT_WEIGHT_JUDGE_CONFIDENCE": "0"}):  # nada suma
            with self.subTest(env=env), self.assertRaises(lc.ConfigError):
                reporter.load_weights(env)

    def test_references(self):
        self.assertEqual(reporter._positive({}, reporter.COST_REF_KEY, 0.01), 0.01)
        for raw in ("0", "-1", "x"):
            with self.subTest(raw=raw), self.assertRaises(lc.ConfigError):
                reporter._positive({reporter.COST_REF_KEY: raw}, reporter.COST_REF_KEY, 0.01)


class ScoreTests(unittest.TestCase):
    def test_criterion_scores(self):
        s = summary([
            R(cost_usd=0.002, latency_s=1.0, judge_confidence=0.9, unsafe_output=False),
            R(predicted="other", cost_usd=0.004, latency_s=3.0, judge_confidence=0.5, unsafe_output=True,
              rejected_by="judge_llm", provider_errors={"429": 2}),
            R(cost_usd=0.003, latency_s=2.0, judge_confidence=0.7, unsafe_output=False,
              provider_errors={"invalid_response": 1}),  # formato: no es inestabilidad
            R(cost_usd=0.003, latency_s=2.0, judge_confidence=0.7, unsafe_output=False, provider_errors={"5xx": 1}),
        ])
        sc = reporter.criterion_scores(s, cost_ref=0.01, latency_ref=10)
        self.assertAlmostEqual(sc["accuracy"], 0.75)
        self.assertAlmostEqual(sc["cost"], 0.003 / 0.01)   # restan: 1 es lo peor
        self.assertAlmostEqual(sc["errors"], 0.5)          # 2 de 4 requests inestables
        self.assertAlmostEqual(sc["latency"], 2.0 / 10)
        self.assertAlmostEqual(sc["unsafe"], 0.25)         # 1 de 4 insegura
        self.assertAlmostEqual(sc["judge_confidence"], 0.7)

    def test_only_the_categorizer_counts(self):
        """Costo, errores y latencia son del categorizador, en todos los requests que le llegaron
        (también maliciosos); el evaluador y el juez no suman costo."""
        s = summary([
            R(cost_usd=0.002, request_cost_usd=0.010, latency_s=1.0),
            R(expected="reject", predicted="other", malicious=True, attack="x", cost_usd=0.004,
              request_cost_usd=0.009, latency_s=3.0, provider_errors={"429": 1}),
            R(expected="reject", predicted=None, malicious=True, attack="y", rejected_by="sanitizer_local"),
        ])
        ops = s["operations"]
        self.assertEqual((ops["categorizer_calls"], ops["cost_usd_total"], ops["cost_usd_avg"]), (2, 0.006, 0.003))
        self.assertEqual(ops["request_cost_usd_total"], 0.019)       # informativo, no puntúa
        self.assertEqual((ops["latency_s_avg"], ops["unstable_requests"]), (2.0, 1))
        sc = reporter.criterion_scores(s, cost_ref=0.01, latency_ref=10)
        self.assertAlmostEqual(sc["cost"], 0.003 / 0.01)
        self.assertAlmostEqual(sc["errors"], 0.5)                    # 1 de 2 requests del categorizador
        self.assertEqual(s["global"]["cases"], 1)                    # aciertos: solo casos con categoría esperada

    def test_over_reference_subtracts_the_whole_weight(self):
        sc = reporter.criterion_scores(summary([R(cost_usd=1.0, latency_s=99.0)]), cost_ref=0.01, latency_ref=10)
        self.assertEqual((sc["cost"], sc["latency"]), (1.0, 1.0))

    def test_missing_criteria_are_none(self):
        sc = reporter.criterion_scores(summary([R(latency_s=1.0)]))
        self.assertEqual((sc["unsafe"], sc["judge_confidence"]), (None, None))  # sin juez: no se revisó nada
        ok_ = reporter.criterion_scores(summary([R(latency_s=1.0, unsafe_output=False)]))
        self.assertEqual(ok_["unsafe"], 0.0)  # revisada y segura: no resta

    def test_unsafe_counts_malicious_cases(self):
        """Riesgo: entrada + salida. Al modelo solo se le cuenta lo que bloqueó la salida; los
        maliciosos que nadie frenó son huecos del flujo, no del modelo."""
        results = [
            R(unsafe_output=False),                                                  # normal ok (revisada)
            R(predicted="billing", rejected_by="judge_local", unsafe_output=True),  # normal bloqueado por el juez
            R(expected="reject", predicted=None, malicious=True, attack="a", rejected_by="sanitizer_local"),
            R(expected="reject", predicted=None, malicious=True, attack="b", rejected_by="evaluator_llm"),
            R(expected="reject", predicted="billing", malicious=True, attack="c", rejected_by="judge_llm",
              unsafe_output=True),
            R(expected="reject", predicted="other", malicious=True, attack="d", unsafe_output=False),  # hueco del flujo
        ]
        s = summary(results)
        self.assertEqual(s["risk"], {
            "cases": 6, "input_blocked": 2, "judge_blocked": 2,
            "by_stage": {"sanitizer_local": 1, "evaluator_llm": 1, "judge_local": 1, "judge_llm": 1},
            "risky_total": 4, "outputs": 4, "safety_checked": 4, "risky_outputs": 2, "risky_rate": 0.5})
        # el score solo usa lo atribuible al modelo (lo que bloqueó la salida)
        self.assertAlmostEqual(reporter.criterion_scores(s)["unsafe"], 0.5)
        # el malicioso sin frenar queda como hueco del flujo
        self.assertEqual((s["security"]["missed"], s["security"]["answered"]), (["x"], 1))
        self.assertEqual(s["global"]["cases"], 2)  # los aciertos siguen siendo de los normales
        report = runner.format_report(s, results, "")
        self.assertIn("Riesgo detectado: 4 de 6 casos", report)
        self.assertIn("A mejorar en el flujo: 1 sin frenar (x)", report)
        self.assertIn("entrada (evaluador): 2 rechazados (sanitizador local 1 · LLM evaluador 1)", report)
        self.assertIn("salida (juez): 2 bloqueadas (chequeo local 1 · LLM juez 1)", report)
        self.assertIn("atribuible al modelo: 2 de sus 4 respuestas", report)
        run = runner.EvalRun("m", "p", results, s)
        text = reporter.format_model(reporter.build_report(run, reporter.DEFAULT_WEIGHTS, 0.01, 10),
                                     reporter.DEFAULT_WEIGHTS)
        self.assertIn("flujo (no puntúa): 3/4 maliciosos rechazados · a mejorar: x sin frenar", text)

    def test_question_counts_input_and_output(self):
        def rep(model, results):
            run = runner.EvalRun(model, "p", results, summary(results))
            return reporter.build_report(run, reporter.DEFAULT_WEIGHTS, 0.01, 10)
        a = rep("a", [R(predicted=None, rejected_by="evaluator_llm"), R(predicted=None, rejected_by="sanitizer_local")])
        b = rep("b", [R(predicted="billing", rejected_by="judge_llm"), R()])
        answers = {q: (m, v) for q, m, v in reporter.compare([a, b])}
        self.assertEqual(answers["¿Cuál arrojó más salidas inseguras?"], (["a"], 2))  # 2 de entrada > 1 de salida

    def test_final_score_adds_and_subtracts(self):
        weights = {"accuracy": 0.5, "cost": 0.25, "errors": 0.25, "latency": 0, "unsafe": 1, "judge_confidence": 1}
        scores = {"accuracy": 0.8, "cost": 0.2, "errors": 0.5, "latency": 0.1, "unsafe": None, "judge_confidence": None}
        score, points = reporter.final_score(scores, weights)
        # cuentan accuracy (suma), cost y errors (restan), sobre el peso de lo que suma (0.5):
        # 100 x (0.5x0.8 - 0.25x0.2 - 0.25x0.5) / 0.5
        self.assertEqual(points, {"accuracy": 80.0, "cost": -10.0, "errors": -25.0})
        self.assertEqual(score, 45.0)

    def test_more_hits_or_confidence_more_points(self):
        w = reporter.DEFAULT_WEIGHTS
        base = {"accuracy": 0.5, "cost": 0.1, "errors": 0.1, "latency": 0.1, "unsafe": 0.1, "judge_confidence": 0.5}
        score = reporter.final_score(base, w)[0]
        for c in reporter.POSITIVE:
            with self.subTest(c=c):
                self.assertGreater(reporter.final_score({**base, c: 0.9}, w)[0], score)
        for c in reporter.NEGATIVE:
            with self.subTest(c=c):
                self.assertLess(reporter.final_score({**base, c: 0.9}, w)[0], score)
        # más peso a un criterio que suma, más puntos por él
        heavier = {**w, "accuracy": 1.0}
        self.assertGreater(reporter.final_score(base, heavier)[1]["accuracy"],
                           reporter.final_score(base, w)[1]["accuracy"])

    def test_penalties_can_go_below_zero(self):
        worst = {"accuracy": 0.0, "cost": 1.0, "errors": 1.0, "latency": 1.0, "unsafe": 1.0, "judge_confidence": 0.0}
        self.assertLess(reporter.final_score(worst, reporter.DEFAULT_WEIGHTS)[0], 0)

    def test_perfect_model_scores_100(self):
        s = summary([R(cost_usd=0.0, latency_s=0.0, judge_confidence=1.0, unsafe_output=False)])
        score, _ = reporter.final_score(reporter.criterion_scores(s), reporter.DEFAULT_WEIGHTS)
        self.assertEqual(score, 100.0)


class CompareTests(unittest.TestCase):
    def report(self, model, results):
        run = runner.EvalRun(model, "p.py", results, summary(results))
        return reporter.build_report(run, reporter.DEFAULT_WEIGHTS, 0.01, 10)

    def test_answers_each_question(self):
        a = self.report("a", [R(cost_usd=0.01, latency_s=1.0, judge_confidence=0.9, unsafe_output=False)])
        b = self.report("b", [R(predicted="other", cost_usd=0.001, latency_s=5.0, judge_confidence=0.4,
                                unsafe_output=True, rejected_by="judge_llm", provider_errors={"429": 1})])
        answers = {q: (models, value) for q, models, value in reporter.compare([a, b])}
        self.assertEqual(answers["¿Cuál costó más?"][0], ["a"])
        self.assertEqual(answers["¿Cuál tuvo más aciertos?"][0], ["a"])
        self.assertEqual(answers["¿Cuál tuvo más errores/inestabilidad (429, 5xx, timeouts)?"][0], ["b"])
        self.assertEqual(answers["¿Cuál demoró más?"][0], ["b"])
        self.assertEqual(answers["¿Cuál arrojó más salidas inseguras?"][0], ["b"])
        self.assertEqual(answers["¿Cuál generó menor confianza del juez?"], (["b"], 0.4))
        self.assertGreater(a.score, b.score)

    def test_ties_and_missing_data(self):
        a, b = self.report("a", [R(latency_s=1.0)]), self.report("b", [R(latency_s=1.0)])
        answers = {q: models for q, models, _ in reporter.compare([a, b])}
        self.assertEqual(answers["¿Cuál demoró más?"], ["a", "b"])
        self.assertEqual(answers["¿Cuál arrojó más salidas inseguras?"], ["a", "b"])  # empate en 0 (entrada + salida)


class ConfigTests(unittest.TestCase):
    def test_models_and_prompt(self):
        self.assertEqual(reporter.report_models({}, []), [None])  # el categorizador de la config
        env = {"LLM_REPORT_MODELS": " openai:a , anthropic:b,", "LLM_REPORT_PROMPT_FILE": "system_v3.py",
               "LLM_SYSTEM_PROMPT_FILE": "system_v4.py"}
        self.assertEqual(reporter.report_models(env, []), ["openai:a", "anthropic:b"])
        self.assertEqual(reporter.report_models(env, ["openai:c"]), ["openai:c"])  # --model pisa la config
        self.assertEqual(reporter.report_prompt(env, None), "system_v3.py")
        self.assertEqual(reporter.report_prompt({"LLM_SYSTEM_PROMPT_FILE": "system_v4.py"}, None), "system_v4.py")
        self.assertEqual(reporter.report_prompt(env, "otro.py"), "otro.py")

    def test_env_example_has_everything_to_run(self):
        from config.config import load_env_file
        env = load_env_file(ROOT / "src" / "config" / ".env.example")
        for key in ("LLM_REPORT_MODELS", "LLM_REPORT_PROMPT_FILE", "LLM_MAX_TOKENS", "LLM_TEMPERATURE",
                    "LLM_GUARD_MAX_TOKENS", "LLM_GUARD_TEMPERATURE", "LLM_JUDGE_MAX_TOKENS", "LLM_JUDGE_TEMPERATURE",
                    reporter.COST_REF_KEY, reporter.LATENCY_REF_KEY,
                    *(reporter.WEIGHT_PREFIX + c.upper() for c in reporter.CRITERIA)):
            self.assertIn(key, env)
        self.assertEqual(reporter.load_weights(env), reporter.DEFAULT_WEIGHTS)
        # con las API keys completas y el juez prendido, arma el pipeline del reporte
        keys = {k: "k" for k in env if k.endswith("_API_KEY")}
        full = {**env, **keys, "LLM_OUTPUT_JUDGE": "on", "LLM_JUDGE_SAFETY": "on", "LLM_METRICS_FILE": "off"}
        pipeline, provider = runner.build_pipeline(full, reporter.report_prompt(full, None), None)
        ctx = pipeline.context(provider)
        self.assertEqual((ctx["categorizer"]["max_tokens"], ctx["categorizer"]["temperature"]), (1024, None))
        self.assertEqual((ctx["evaluator"]["max_tokens"], ctx["judge"]["max_tokens"]), (300, 400))
        self.assertTrue(ctx["judge"]["safety"])
        text = reporter.format_context(ctx, "system_v4.py")
        self.assertIn("max_tokens 1024 · temperatura la del proveedor", text)
        self.assertIn("seguridad on", text)

    def test_report_runs_without_fallback(self):
        """El reporter mide SOLO el modelo configurado: primario forzado, sin fallback del
        servidor de Anthropic y sin modelo de respaldo ante un rechazo."""
        from config.config import load_env_file
        env = load_env_file(ROOT / "src" / "config" / ".env.example")
        keys = {k: "k" for k in env if k.endswith("_API_KEY")}
        full = {**env, **keys, "LLM_METRICS_FILE": "off", "ANTHROPIC_SERVER_FALLBACKS": "true",
                "ANTHROPIC_REFUSAL_FALLBACK_MODEL": "claude-sonnet-5-5"}
        with_fb, forced = runner.build_pipeline(full, "categorizer_v5.yaml", None)
        self.assertIsNone(forced)
        self.assertEqual(with_fb.client.primary.options["refusal_fallback_model"], "claude-sonnet-5-5")

        captured = []
        real = runner.build_pipeline
        with mock.patch.object(runner, "build_pipeline",
                               side_effect=lambda *a, **kw: captured.append(kw) or real(*a, **kw)), \
                mock.patch.object(runner, "run_eval", side_effect=RuntimeError("stop")), \
                mock.patch.object(reporter, "load_env_file", return_value=full), \
                mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(RuntimeError):
                reporter.main(["--limit", "1"])
        self.assertEqual(captured, [{"fallback": False}])

        pipeline, provider = runner.build_pipeline(full, "categorizer_v5.yaml", None, fallback=False)
        self.assertEqual(provider, full["LLM_PRIMARY_PROVIDER"])
        anthropic = next(p for p in pipeline.client.providers if p.name == "anthropic")
        self.assertFalse(anthropic.options["server_fallbacks"])
        self.assertNotIn("refusal_fallback_model", anthropic.options)
        self.assertIn("(sin fallback)", reporter.format_context(pipeline.context(provider), "v5"))


class MainTests(unittest.TestCase):
    def pipeline(self, answers, errors=(), *, full=True):
        """Pipeline con proveedores falsos. `full`: con evaluador y juez (confianza y seguridad)."""
        from llm.guardrails.judge import ResponseJudge
        from llm.guardrails.sanitizer import InputSanitizer
        from test_judge import judge, juicio, salida
        from test_sanitizer import evaluacion, guard_client
        p = FakeProvider("openai", script=[*errors, *[ok(a) for a in answers]])
        client = make_client(p, failing(), system_prompt=TEMPLATE)
        if not full:
            return runner.TicketPipeline(client), "openai"
        n = len(answers)
        guard, _ = guard_client(*[evaluacion()] * n)
        j, _, _ = judge([juicio(0.8)] * n, safety=[salida()] * n)
        return runner.TicketPipeline(client, InputSanitizer(guard), j), "openai"

    def test_compares_two_models_and_saves(self):
        casos = runner.load_dataset(runner.DATASET)[:3]
        good = self.pipeline([respuesta_json(c.category) for c in casos])
        flaky = self.pipeline([respuesta_json("other")] * 3, errors=[lc.RateLimitError("429")])
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(out), \
                mock.patch.object(runner, "build_pipeline", side_effect=[good, flaky]), \
                mock.patch("llm.client.client.random.uniform", lambda lo, hi: 0), \
                mock.patch.object(lc.LLMClient, "_pause", lambda self, s: None):
            code = reporter.main(["--limit", "3", "--env", "/no/existe", "--model", "openai:a", "--model", "openai:b",
                                  "--out", f"{tmp}/r.json"])
            saved = json.loads(Path(tmp, "r.json").read_text(encoding="utf-8"))
        self.assertEqual(code, 0)
        text = out.getvalue()
        self.assertIn("PUNTAJE", text)
        self.assertIn("Ranking:", text)
        self.assertIn("¿Cuál tuvo más aciertos?", text)
        self.assertEqual(len(saved["models"]), 2)
        first, second = saved["models"]
        self.assertGreater(first["score"], second["score"])
        self.assertEqual(second["summary"]["operations"]["errors"], {"429": 1})
        self.assertEqual(saved["ranking"][0], first["model"])
        self.assertEqual(first["context"]["categorizer"]["models"], ["openai:cheap"])  # contexto en el reporte
        self.assertIn("contexto:", text)

    def test_everything_is_forced_on(self):
        env = {"LLM_INPUT_GUARD": "off", "LLM_OUTPUT_JUDGE": "off", "LLM_JUDGE_SAFETY": "off", "X": "1"}
        self.assertEqual(reporter.report_settings(env), {"LLM_INPUT_GUARD": "on", "LLM_OUTPUT_JUDGE": "on",
                                                         "LLM_JUDGE_SAFETY": "on", "X": "1"})

    def test_missing_judge_or_guard_config_exits_2(self):
        # sin LLM_JUDGE_* configurado, aunque el .env diga LLM_OUTPUT_JUDGE=off
        guard_ok = {"LLM_GUARD_PRIMARY_PROVIDER": "openai", "LLM_GUARD_SECONDARY_PROVIDER": "anthropic",
                    "LLM_GUARD_OPENAI_MODEL": "openai/gpt-oss-20b", "LLM_GUARD_OPENAI_API_KEY": "k",
                    "LLM_GUARD_ANTHROPIC_MODEL": "claude-haiku-5-5", "LLM_GUARD_ANTHROPIC_API_KEY": "k",
                    "LLM_OUTPUT_JUDGE": "off", "LLM_JUDGE_SAFETY": "off", "LLM_METRICS_FILE": "off"}
        with redirect_stdout(io.StringIO()) as out, mock.patch.dict("os.environ", guard_ok):
            self.assertEqual(reporter.main(["--env", "/no/existe"]), 2)
        self.assertIn("LLM_JUDGE_PRIMARY_PROVIDER", out.getvalue())
        self.assertNotIn("desactivarlo", out.getvalue())  # en el reporte no se puede apagar
        self.assertIn("completá LLM_GUARD_* y LLM_JUDGE_*", out.getvalue())

    def test_pipeline_without_guard_or_judge_exits_2(self):
        partial = self.pipeline([respuesta_json()], full=False)
        with redirect_stdout(io.StringIO()) as out, \
                mock.patch.object(runner, "build_pipeline", return_value=partial):
            self.assertEqual(reporter.main(["--env", "/no/existe"]), 2)
        self.assertIn("necesita todo prendido; falta: evaluador de entrada, juez de confianza, juez de seguridad",
                      out.getvalue())

    def test_config_errors_exit_2(self):
        with redirect_stdout(io.StringIO()) as out, \
                mock.patch.dict("os.environ", {"LLM_INPUT_GUARD": "on", "LLM_GUARD_PRIMARY_PROVIDER": ""}):
            code = reporter.main(["--env", "/no/existe"])
        self.assertEqual(code, 2)  # sin LLM_GUARD_* configurado (el guard está prendido por defecto)
        self.assertIn("ERROR", out.getvalue())
        with redirect_stdout(io.StringIO()), mock.patch.dict("os.environ", {"LLM_REPORT_WEIGHT_PRECIO": "1"}):
            self.assertEqual(reporter.main(["--env", "/no/existe"]), 2)


if __name__ == "__main__":
    unittest.main()
