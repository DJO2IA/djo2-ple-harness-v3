"""Offline regression tests for engineering_checks.py."""

import json
import math
import subprocess
import sys
import unittest

import engineering_checks as e


class UnitChecks(unittest.TestCase):
    def test_force_prefix(self):
        self.assertEqual(e.convert(2.5, "kN", "N")["converted_value"], 2500)

    def test_length_prefix(self):
        self.assertEqual(e.convert(1250, "mm", "m")["converted_value"], 1.25)

    def test_pressure_prefix(self):
        self.assertEqual(e.convert(355, "MPa", "Pa")["converted_value"], 355e6)

    def test_area_is_squared(self):
        self.assertEqual(e.convert(1e6, "mm2", "m2")["converted_value"], 1)

    def test_volume_is_cubed(self):
        self.assertEqual(e.convert(1e9, "mm3", "m3")["converted_value"], 1)

    def test_energy(self):
        self.assertEqual(e.convert(1, "kWh", "MJ")["converted_value"], 3.6)

    def test_imperial_length(self):
        self.assertAlmostEqual(e.convert(1, "ft", "mm")["converted_value"], 304.8)

    def test_dimension_mismatch_fails_closed(self):
        with self.assertRaisesRegex(e.EngineeringCheckError, "dimension mismatch"):
            e.convert(1, "kN", "mm")

    def test_unknown_unit_fails_closed(self):
        with self.assertRaisesRegex(e.EngineeringCheckError, "unsupported unit"):
            e.convert(1, "furlong", "m")

    def test_nan_rejected(self):
        with self.assertRaisesRegex(e.EngineeringCheckError, "finite"):
            e.convert(math.nan, "m", "mm")


class FormulaChecks(unittest.TestCase):
    def test_stress(self):
        r = e.formula({"kind": "stress", "inputs": {"force": {"value": 100, "unit": "kN"}, "area": {"value": 500, "unit": "mm2"}}, "to_unit": "MPa"})
        self.assertAlmostEqual(r["value"], 200)

    def test_moment(self):
        r = e.formula({"kind": "moment", "inputs": {"force": {"value": 10, "unit": "kN"}, "length": {"value": 2, "unit": "m"}}, "to_unit": "kN*m"})
        self.assertAlmostEqual(r["value"], 20)

    def test_dc_power(self):
        r = e.formula({"kind": "dc_power", "inputs": {"voltage": {"value": 400, "unit": "V"}, "current": {"value": 50, "unit": "A"}}, "to_unit": "kW"})
        self.assertAlmostEqual(r["value"], 20)

    def test_three_phase_power(self):
        r = e.formula({"kind": "three_phase_power", "inputs": {"voltage": {"value": 400, "unit": "V"}, "current": {"value": 100, "unit": "A"}, "power_factor": 0.9}, "to_unit": "kW"})
        self.assertAlmostEqual(r["value"], math.sqrt(3) * 400 * 100 * 0.9 / 1000)

    def test_power_factor_out_of_range(self):
        with self.assertRaisesRegex(e.EngineeringCheckError, "power_factor"):
            e.formula({"kind": "three_phase_power", "inputs": {"voltage": {"value": 400, "unit": "V"}, "current": {"value": 100, "unit": "A"}, "power_factor": 1.1}})

    def test_resistance(self):
        r = e.formula({"kind": "resistance", "inputs": {"voltage": {"value": 230, "unit": "V"}, "current": {"value": 10, "unit": "A"}}})
        self.assertAlmostEqual(r["value"], 23)

    def test_zero_current_rejected(self):
        with self.assertRaisesRegex(e.EngineeringCheckError, "nonzero"):
            e.formula({"kind": "resistance", "inputs": {"voltage": {"value": 230, "unit": "V"}, "current": {"value": 0, "unit": "A"}}})


class PlausibilityChecks(unittest.TestCase):
    def test_ratio(self):
        self.assertTrue(e.check({"kind": "ratio", "name": "efficiency", "value": 0.92})["passed"])
        self.assertFalse(e.check({"kind": "ratio", "name": "efficiency", "value": 1.02})["passed"])

    def test_deflection_span(self):
        good = e.check({"kind": "deflection_span", "name": "beam", "deflection": 10, "deflection_unit": "mm", "span": 6, "span_unit": "m", "limit_ratio": 250})
        bad = e.check({"kind": "deflection_span", "name": "beam", "deflection": 30, "deflection_unit": "mm", "span": 6, "span_unit": "m", "limit_ratio": 250})
        self.assertTrue(good["passed"])
        self.assertFalse(bad["passed"])

    def test_compare_converts_units(self):
        r = e.check({"kind": "compare", "name": "capacity", "left_value": 1500, "left_unit": "N", "operator": "<=", "right_value": 2, "right_unit": "kN"})
        self.assertTrue(r["passed"])

    def test_evaluate_fails_on_failed_check(self):
        r = e.evaluate({"checks": [{"kind": "positive", "name": "area", "value": -1}]})
        self.assertFalse(r["ok"])
        self.assertEqual(r["failed_checks"], ["area"])

    def test_evaluate_collects_errors(self):
        r = e.evaluate({"quantities": [{"name": "bad", "value": 1, "unit": "kN", "to_unit": "m"}]})
        self.assertFalse(r["ok"])
        self.assertEqual(r["errors"][0]["section"], "quantities")

    def test_cli_exit_codes(self):
        good = subprocess.run([sys.executable, e.__file__, json.dumps({"checks": [{"kind": "ratio", "value": 0.8}]})], capture_output=True, text=True)
        bad = subprocess.run([sys.executable, e.__file__, json.dumps({"checks": [{"kind": "ratio", "value": 1.8}]})], capture_output=True, text=True)
        self.assertEqual(good.returncode, 0)
        self.assertEqual(bad.returncode, 2)
        self.assertTrue(json.loads(good.stdout)["ok"])


class EdgeCaseChecks(unittest.TestCase):
    def assert_json_safe(self, payload, expected_ok):
        result = e.evaluate(payload)
        self.assertEqual(result["ok"], expected_ok)
        json.dumps(result, allow_nan=False)
        return result

    def test_zero_deflection_is_valid_json(self):
        r = self.assert_json_safe({"checks": [{"kind": "deflection_span", "deflection": 0, "deflection_unit": "mm", "span": 6, "span_unit": "m", "limit_ratio": 250}]}, True)
        self.assertIsNone(r["checks"][0]["ratio"])
        self.assertTrue(r["checks"][0]["passed"])

    def test_zero_and_negative_area_rejected(self):
        for area in (0, -1):
            with self.subTest(area=area):
                self.assert_json_safe({"formulas": [{"kind":"stress", "inputs":{"force":{"value":1,"unit":"N"},"area":{"value":area,"unit":"m2"}}}]}, False)

    def test_overflow_conversion_rejected(self):
        self.assert_json_safe({"quantities":[{"value":1e308,"unit":"MN","to_unit":"N"}]}, False)
        self.assert_json_safe({"quantities":[{"value":1e308,"unit":"m","to_unit":"mm"}]}, False)

    def test_malformed_sections_and_entries(self):
        for payload in ({"checks":{}}, {"quantities":[None]}, {"formulas":[1]}, {"checks":[[]]}, {"formulas":[{"kind":"stress","inputs":{"force":3}}]}):
            with self.subTest(payload=payload):
                self.assert_json_safe(payload, False)

    def test_one_sided_range(self):
        self.assert_json_safe({"checks":[{"kind":"range","value":2,"min":1}]}, True)
        self.assert_json_safe({"checks":[{"kind":"range","value":2,"max":1}]}, False)
        self.assert_json_safe({"checks":[{"kind":"range","value":2}]}, False)
        self.assert_json_safe({"checks":[{"kind":"range","value":2,"min":-math.inf}]}, False)

    def test_boolean_is_not_quantity(self):
        self.assert_json_safe({"quantities":[{"value":True,"unit":"m"}]}, False)

    def test_formula_overflow_rejected(self):
        self.assert_json_safe({"formulas":[{"kind":"moment","inputs":{"force":{"value":1e308,"unit":"N"},"length":{"value":1e308,"unit":"m"}}}]}, False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
