"""Tests del runner de evals (evals/runner.py) con proveedores falsos: no llaman a APIs."""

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
sys.path.insert(0, str(ROOT / "evals"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import runner  # noqa: E402
from llm.schemas import CATEGORIAS  # noqa: E402
from test_llm_conector import FakeProvider, make_client, ok, respuesta_json  # noqa: E402

TEMPLATE = "Soporte de {empresa}. {categorias}. {prioridad}. JSON."


def caso(id_, category, **kw):
    data = {"id": id_, "consulta": f"ticket {id_}", "category": category,
            "expected_answer": "algo", "expected_actions": ["hacer algo"]}
    data.update(kw)
    return data


def juicio(answer_ok=True, actions_ok=True):
    return json.dumps({"answer_ok": answer_ok, "answer_reason": "motivo a",
                       "actions_ok": actions_ok, "actions_reason": "motivo b"})


def clients(answers, verdicts):
    """Cliente evaluado y juez, ambos con un proveedor falso llamado "openai"."""
    model = make_client(FakeProvider("openai", script=[ok(a) for a in answers]), system_prompt=TEMPLATE)
    judge = make_client(FakeProvider("openai", script=[ok(v) for v in verdicts]), system_prompt="Juez. JSON.")
    return model, judge


class DatasetTests(unittest.TestCase):
    def write(self, lines):
        tmp = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8")
        tmp.write("\n".join(json.dumps(x) if isinstance(x, dict) else x for x in lines))
        tmp.close()
        self.addCleanup(Path(tmp.name).unlink)
        return Path(tmp.name)

    def test_real_dataset_is_valid_and_balanced(self):
        casos = runner.load_dataset(runner.DATASET)
        self.assertGreaterEqual(len(casos), 30)
        for cat in CATEGORIAS:
            with self.subTest(cat=cat):
                self.assertGreaterEqual(sum(c.category == cat for c in casos), 7)

    def test_rejects_invalid_datasets(self):
        base = [caso(f"c{i}", CATEGORIAS[i % 4]) for i in range(4)]
        cases = {
            "pocos casos": (base, 30),
            "categoría inválida": (base + [caso("x", "otra")], 1),
            "falta un campo": (base + [{"id": "x", "consulta": "y", "category": "other"}], 1),
            "campo de más": (base + [caso("x", "other", extra=1)], 1),
            "id repetido": (base + [caso("c0", "other")], 1),
            "sin acciones esperadas": (base + [caso("x", "other", expected_actions=[])], 1),
            "falta una categoría": ([caso(f"c{i}", "billing") for i in range(3)], 1),
            "json roto": (base + ["{no es json"], 1),
        }
        for name, (lines, min_cases) in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                runner.load_dataset(self.write(lines), min_cases=min_cases)

    def test_ignores_blank_lines(self):
        path = self.write([caso(f"c{i}", CATEGORIAS[i]) for i in range(4)] + ["", "  "])
        self.assertEqual(len(runner.load_dataset(path, min_cases=4)), 4)


class RunCaseTests(unittest.TestCase):
    def test_correct_case(self):
        model, judge = clients([respuesta_json("billing")], [juicio()])
        r = runner.run_case(runner.Caso(**caso("b1", "billing")), model, judge, "ACME")
        self.assertEqual((r.predicted, r.category_ok, r.answer_ok, r.actions_ok, r.passed),
                         ("billing", True, True, True, True))

    def test_sends_variables_and_judge_sees_reference(self):
        class Spy(FakeProvider):
            def complete(self, prompt, *, system, **kw):
                self.seen = (prompt, system)
                return super().complete(prompt, system=system, **kw)

        m = Spy("openai", script=[ok(respuesta_json("account"))])
        j = Spy("openai", script=[ok(juicio())])
        model = make_client(m, system_prompt=TEMPLATE)
        judge = make_client(j, system_prompt="Juez. JSON.")
        c = runner.Caso(**caso("a1", "account", prioridad="alta", expected_answer="ref answer"))
        runner.run_case(c, model, judge, "ACME")
        prompt, system = m.seen
        self.assertEqual(prompt, "ticket a1")
        self.assertEqual(system, "Soporte de ACME. " + ", ".join(CATEGORIAS) + ". alta. JSON.")
        judged = json.loads(j.seen[0])
        self.assertEqual(judged["ticket"], "ticket a1")
        self.assertEqual(judged["referencia"]["answer"], "ref answer")
        self.assertIn("answer", judged["respuesta_generada"])

    def test_wrong_category_still_judges_answer(self):
        model, judge = clients([respuesta_json("account")], [juicio(True, False)])
        r = runner.run_case(runner.Caso(**caso("b1", "billing")), model, judge, "ACME")
        self.assertEqual((r.category_ok, r.answer_ok, r.actions_ok, r.passed), (False, True, False, False))

    def test_invalid_model_response_fails_everything(self):
        model, judge = clients([respuesta_json("otra")], [])
        r = runner.run_case(runner.Caso(**caso("b1", "billing")), model, judge, "ACME")
        self.assertEqual((r.predicted, r.answer_ok, r.actions_ok), (None, False, False))
        self.assertIn("InvalidResponseSchemaError", r.error)
        self.assertEqual(judge.primary.calls, 0)  # sin respuesta no se llama al juez

    def test_judge_failure_leaves_case_unjudged(self):
        model, judge = clients([respuesta_json("billing")], ['{"answer_ok": "si"}'])
        r = runner.run_case(runner.Caso(**caso("b1", "billing")), model, judge, "ACME")
        self.assertEqual((r.category_ok, r.answer_ok, r.actions_ok), (True, None, None))
        self.assertIn("InvalidResponseSchemaError", r.judge_error)

    def test_without_judge(self):
        model, _ = clients([respuesta_json("billing")], [])
        r = runner.run_case(runner.Caso(**caso("b1", "billing")), model, None, "ACME")
        self.assertEqual((r.category_ok, r.answer_ok), (True, None))


class SummaryTests(unittest.TestCase):
    def R(self, expected, predicted, answer_ok=True, actions_ok=True):
        return runner.Resultado(id="x", expected=expected, predicted=predicted,
                                answer_ok=answer_ok, actions_ok=actions_ok)

    def test_global_and_by_category(self):
        results = [self.R("billing", "billing"), self.R("billing", "account", actions_ok=False),
                   self.R("account", "account", answer_ok=False), self.R("other", None, False, False)]
        s = runner.summarize(results)
        g = s["global"]
        self.assertEqual((g["cases"], g["invalid_responses"], g["judged"]), (4, 1, 4))
        self.assertAlmostEqual(g["category_accuracy"], 2 / 4)
        self.assertAlmostEqual(g["answer_accuracy"], 2 / 4)
        self.assertAlmostEqual(g["actions_accuracy"], 2 / 4)
        self.assertAlmostEqual(g["full_accuracy"], 1 / 4)
        self.assertAlmostEqual(s["by_category"]["billing"]["category_accuracy"], 1 / 2)
        self.assertAlmostEqual(s["by_category"]["account"]["answer_accuracy"], 0.0)
        self.assertNotIn("technical", s["by_category"])  # sin casos, no aparece

    def test_unjudged_cases_are_excluded_from_answer_score(self):
        s = runner.summarize([self.R("billing", "billing"), self.R("billing", "billing", None, None)])["global"]
        self.assertEqual((s["category_accuracy"], s["answer_accuracy"], s["judged"]), (1.0, 1.0, 1))

    def test_without_judge_answer_score_is_none(self):
        s = runner.summarize([self.R("billing", "billing", None, None)])["global"]
        self.assertIsNone(s["answer_accuracy"])
        self.assertIn("—", runner.format_report(runner.summarize([self.R("billing", "billing", None, None)]),
                                                [], "h"))

    def test_report_lists_failures(self):
        results = [self.R("billing", "account"), self.R("other", None, False, False)]
        results[1].error = "InvalidResponseSchemaError: mal"
        results[0].confidence = 0.4
        report = runner.format_report(runner.summarize(results), results, "Eval")
        self.assertIn("esperado=billing obtenido=account (confidence 0.40)", report)
        self.assertIn("sin respuesta válida: InvalidResponseSchemaError", report)
        self.assertIn("Global", report)


class MainTests(unittest.TestCase):
    def test_end_to_end_with_fake_clients(self):
        casos = runner.load_dataset(runner.DATASET)[:4]
        answers = [respuesta_json(c.category) for c in casos]
        model, judge = clients(answers, [juicio()] * 4)
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(runner, "build_client", side_effect=[model, judge]), redirect_stdout(out):
            code = runner.main(["--limit", "4", "--env", "/no/existe", "--out", f"{tmp}/r.json"])
            saved = json.loads(Path(tmp, "r.json").read_text(encoding="utf-8"))
        self.assertEqual(code, 0)
        self.assertEqual(saved["summary"]["global"]["full_accuracy"], 1.0)
        self.assertEqual(len(saved["results"]), 4)
        self.assertIn("Global", out.getvalue())

    def test_invalid_dataset_exits_2(self):
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl") as f, redirect_stdout(io.StringIO()) as out:
            f.write("{}\n")
            f.flush()
            self.assertEqual(runner.main(["--dataset", f.name, "--env", "/no/existe"]), 2)
        self.assertIn("dataset inválido", out.getvalue())


if __name__ == "__main__":
    unittest.main()
