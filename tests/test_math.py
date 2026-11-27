import math
import unittest

from fastapi.testclient import TestClient

from inkling_server.app import app
from inkling_server.math_engine import (
    EQUATION_LIBRARY,
    MATH_TOOLS,
    call_math_tool,
    evaluate_expression,
    run_safe_python,
    solve_equation,
    validate_safe_python,
)


class MathEngineTest(unittest.TestCase):
    def test_calculator_expressions_and_guards(self):
        self.assertEqual(evaluate_expression("14 * 7")["result"], 98)
        self.assertAlmostEqual(evaluate_expression("sqrt(3**2 + 4**2)")["result"], 5.0)
        self.assertEqual(evaluate_expression("a * b + c", variables={"a": 6, "b": 7, "c": 8})["result"], 50)
        self.assertEqual(evaluate_expression("round(pi, 4)")["result"], 3.1416)
        self.assertEqual(evaluate_expression("mean([10, 20, 30])")["result"], 20)
        self.assertEqual(evaluate_expression("comb(10, 3)")["result"], 120)

        # Exponent bomb & unsafe identifiers blocked
        with self.assertRaises(ValueError):
            evaluate_expression("9 ** 999999")
        with self.assertRaises(ValueError):
            evaluate_expression("__import__('os').system('echo hi')")

    def test_all_25_equations_present_and_accurate(self):
        self.assertEqual(len(EQUATION_LIBRARY), 25)
        listing = solve_equation(list_all=True)
        self.assertEqual(listing["count"], 25)

        self.assertEqual(solve_equation("quadratic_roots", {"a": 1, "b": -3, "c": 2})["result"]["roots"], [2.0, 1.0])
        self.assertTrue(solve_equation("quadratic_roots", {"a": 1, "b": 0, "c": 1})["result"]["complex"])
        self.assertAlmostEqual(solve_equation("pythagorean", {"a": 3, "b": 4})["result"]["c"], 5.0)
        self.assertAlmostEqual(solve_equation("distance_2d", {"x1": 0, "y1": 0, "x2": 3, "y2": 4})["result"]["distance"], 5.0)
        self.assertAlmostEqual(solve_equation("slope_intercept", {"x1": 0, "y1": 2, "x2": 2, "y2": 6})["result"]["slope"], 2.0)
        self.assertAlmostEqual(solve_equation("circle_metrics", {"radius": 3})["result"]["area"], 9 * math.pi)
        self.assertAlmostEqual(solve_equation("sphere_metrics", {"radius": 3})["result"]["volume"], 36 * math.pi)
        self.assertAlmostEqual(solve_equation("cylinder_metrics", {"radius": 2, "height": 5})["result"]["volume"], 20 * math.pi)
        self.assertAlmostEqual(solve_equation("percentage_change", {"old": 80, "new": 100})["result"]["percent_change"], 25.0)
        self.assertAlmostEqual(solve_equation("compound_interest", {"principal": 1000, "annual_rate": 0.05, "years": 2, "compounds_per_year": 1})["result"]["final_amount"], 1102.5)
        self.assertAlmostEqual(solve_equation("continuous_growth", {"initial": 100, "rate": 0.1, "time": 10})["result"]["final_value"], 100 * math.e)
        self.assertAlmostEqual(solve_equation("loan_payment", {"principal": 12000, "annual_rate": 0.0, "years": 1, "payments_per_year": 12})["result"]["payment"], 1000.0)
        self.assertAlmostEqual(solve_equation("cagr", {"start_value": 100, "end_value": 400, "years": 2})["result"]["cagr"], 1.0)
        self.assertAlmostEqual(solve_equation("roi", {"gain": 150, "cost": 100})["result"]["roi_percent"], 50.0)
        self.assertEqual(solve_equation("descriptive_stats", {"values": [2, 4, 6, 8]})["result"]["mean"], 5.0)
        self.assertAlmostEqual(solve_equation("z_score", {"x": 115, "mean": 100, "stdev": 15})["result"]["z_score"], 1.0)
        self.assertAlmostEqual(solve_equation("normal_pdf_cdf", {"x": 0})["result"]["cdf"], 0.5)
        self.assertAlmostEqual(solve_equation("binomial_probability", {"n": 4, "k": 2, "p": 0.5})["result"]["pmf_exact"], 0.375)
        lr = solve_equation("linear_regression", {"x": [1, 2, 3, 4], "y": [3, 5, 7, 9]})["result"]
        self.assertAlmostEqual(lr["slope"], 2.0)
        self.assertAlmostEqual(lr["intercept"], 1.0)
        self.assertAlmostEqual(lr["r_squared"], 1.0)
        self.assertAlmostEqual(solve_equation("kinematics", {"v0": 10, "a": 2, "t": 5})["result"]["displacement"], 75.0)
        self.assertAlmostEqual(solve_equation("newtons_second_law", {"m": 4, "a": 5})["result"]["F"], 20.0)
        self.assertAlmostEqual(solve_equation("kinetic_potential_energy", {"mass": 2, "velocity": 3, "height": 0})["result"]["kinetic_energy"], 9.0)
        self.assertAlmostEqual(solve_equation("ohms_law_power", {"V": 12, "R": 4})["result"]["P"], 36.0)
        self.assertAlmostEqual(solve_equation("ideal_gas_law", {"V": 1.0, "n": 1.0, "T": 300.0, "R": 8.314})["result"]["P"], 2494.2)
        self.assertAlmostEqual(solve_equation("temperature_convert", {"value": 100, "from_unit": "C"})["result"]["fahrenheit"], 212.0)
        self.assertAlmostEqual(solve_equation("bmi", {"weight_kg": 70, "height_m": 1.75})["result"]["bmi"], 22.86)

    def test_safe_python_runner_algorithms_and_sandbox_security(self):
        # Custom algorithm: Newton-Raphson cube root + exact Fraction arithmetic
        code = """
from fractions import Fraction
x = n
for _ in range(30):
    x = (2 * x + n / (x * x)) / 3
result = {"cbrt": round(x, 6), "exact": Fraction(1, 3) + Fraction(1, 6)}
"""
        out = run_safe_python(code, inputs={"n": 27.0})
        self.assertTrue(out["ok"])
        self.assertEqual(out["result"]["cbrt"], 3.0)
        self.assertEqual(out["result"]["exact"]["numerator"], 1)
        self.assertEqual(out["result"]["exact"]["denominator"], 2)

        # Security checks: block imports, dunders, file/OS access, and infinite loops
        for bad in (
            "import os\nresult = os.listdir('.')",
            "from pathlib import Path\nresult = str(Path('.'))",
            "result = open('VERSION').read()",
            "result = ().__class__.__base__.__subclasses__()",
            "result = __import__('subprocess')",
        ):
            with self.assertRaises(ValueError, msg=f"Should block: {bad}"):
                validate_safe_python(bad)

        with self.assertRaises(TimeoutError):
            run_safe_python("while True:\n    pass", timeout_seconds=0.3)

    def test_rest_routes_and_origin_guard(self):
        client = TestClient(app)
        self.addCleanup(client.close)

        tools = client.get("/api/math/tools").json()["tools"]
        self.assertEqual([t["function"]["name"] for t in tools], [t["function"]["name"] for t in MATH_TOOLS])

        evil = {"Origin": "https://evil.example"}
        local = {"Origin": "http://127.0.0.1:8297"}
        self.assertEqual(client.post("/api/math/call", json={"name": "math_calc", "arguments": {"expression": "2+2"}}, headers=evil).status_code, 403)

        res = client.post("/api/math/call", json={"name": "math_calc", "arguments": {"expression": "19 * 23"}}, headers=local)
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["result"], 437)

        eq_res = client.post("/api/math/call", json={"name": "math_equation", "arguments": {"equation": "pythagorean", "params": {"a": 5, "b": 12}}}, headers=local)
        self.assertEqual(eq_res.status_code, 200)
        self.assertEqual(eq_res.json()["result"]["c"], 13.0)

        py_res = client.post("/api/math/call", json={"name": "math_python", "arguments": {"code": "result = sum(i*i for i in range(1, 11))"}}, headers=local)
        self.assertEqual(py_res.status_code, 200)
        self.assertEqual(py_res.json()["result"], 385)


if __name__ == "__main__":
    unittest.main()
