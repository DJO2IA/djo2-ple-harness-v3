"""Deterministic unit, formula, and plausibility checks for PLE harnesses.

No third-party dependencies.  The module is deliberately small enough to run
inside the competition container and conservative enough to fail closed when a
unit or formula is unknown.

CLI:
    python3 engineering_checks.py '{"quantities": [...], "checks": [...]}'
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from typing import Any


class EngineeringCheckError(ValueError):
    """Raised for malformed or dimensionally invalid input."""


@dataclass(frozen=True)
class Unit:
    dimension: str
    to_si: float
    symbol: str


def _units() -> dict[str, Unit]:
    groups = {
        "dimensionless": [("1", 1.0), ("%", 0.01)],
        "length": [("m", 1.0), ("mm", 1e-3), ("cm", 1e-2), ("km", 1e3), ("in", 0.0254), ("ft", 0.3048)],
        "area": [("m2", 1.0), ("mm2", 1e-6), ("cm2", 1e-4), ("ft2", 0.09290304)],
        "volume": [("m3", 1.0), ("mm3", 1e-9), ("cm3", 1e-6), ("L", 1e-3), ("mL", 1e-6), ("ft3", 0.028316846592)],
        "time": [("s", 1.0), ("min", 60.0), ("h", 3600.0)],
        "mass": [("kg", 1.0), ("g", 1e-3), ("t", 1e3), ("lb", 0.45359237)],
        "force": [("N", 1.0), ("kN", 1e3), ("MN", 1e6), ("lbf", 4.4482216152605)],
        "pressure": [("Pa", 1.0), ("kPa", 1e3), ("MPa", 1e6), ("GPa", 1e9), ("bar", 1e5), ("psi", 6894.757293168), ("ksi", 6_894_757.293168)],
        "moment": [("N*m", 1.0), ("kN*m", 1e3), ("N*mm", 1e-3), ("lbf*ft", 1.3558179483314)],
        "energy": [("J", 1.0), ("kJ", 1e3), ("MJ", 1e6), ("Wh", 3600.0), ("kWh", 3.6e6)],
        "power": [("W", 1.0), ("kW", 1e3), ("MW", 1e6), ("hp", 745.6998715822702)],
        "voltage": [("V", 1.0), ("kV", 1e3), ("mV", 1e-3)],
        "current": [("A", 1.0), ("kA", 1e3), ("mA", 1e-3)],
        "resistance": [("ohm", 1.0), ("kohm", 1e3), ("Mohm", 1e6)],
        "frequency": [("Hz", 1.0), ("kHz", 1e3), ("MHz", 1e6)],
        "temperature_delta": [("K", 1.0), ("degC_delta", 1.0), ("degF_delta", 5.0 / 9.0)],
        "speed": [("m/s", 1.0), ("km/h", 1.0 / 3.6), ("ft/s", 0.3048)],
        "acceleration": [("m/s2", 1.0), ("g0", 9.80665), ("ft/s2", 0.3048)],
        "density": [("kg/m3", 1.0), ("g/cm3", 1e3), ("lb/ft3", 16.01846337396)],
    }
    result: dict[str, Unit] = {}
    for dimension, entries in groups.items():
        for symbol, factor in entries:
            result[symbol] = Unit(dimension, factor, symbol)
    aliases = {
        "m^2": "m2", "mm^2": "mm2", "cm^2": "cm2", "ft^2": "ft2",
        "m^3": "m3", "mm^3": "mm3", "cm^3": "cm3", "ft^3": "ft3",
        "Nm": "N*m", "kNm": "kN*m", "Nmm": "N*mm", "lb": "lb",
        "Ω": "ohm", "kΩ": "kohm", "MΩ": "Mohm", "C_delta": "degC_delta",
    }
    for alias, canonical in aliases.items():
        result[alias] = result[canonical]
    return result


UNITS = _units()
SI_SYMBOL = {
    "dimensionless": "1", "length": "m", "area": "m2", "volume": "m3",
    "time": "s", "mass": "kg", "force": "N", "pressure": "Pa",
    "moment": "N*m", "energy": "J", "power": "W", "voltage": "V",
    "current": "A", "resistance": "ohm", "frequency": "Hz",
    "temperature_delta": "K", "speed": "m/s", "acceleration": "m/s2",
    "density": "kg/m3",
}


def _finite(value: Any, name: str = "value") -> float:
    if isinstance(value, bool):
        raise EngineeringCheckError(f"{name} must be a number, not a boolean")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise EngineeringCheckError(f"{name} must be a number") from exc
    if not math.isfinite(number):
        raise EngineeringCheckError(f"{name} must be finite")
    return number


def unit(symbol: str) -> Unit:
    try:
        return UNITS[str(symbol).strip()]
    except KeyError as exc:
        raise EngineeringCheckError(f"unsupported unit: {symbol!r}") from exc


def convert(value: Any, from_unit: str, to_unit: str) -> dict[str, Any]:
    source, target = unit(from_unit), unit(to_unit)
    if source.dimension != target.dimension:
        raise EngineeringCheckError(
            f"dimension mismatch: {from_unit} is {source.dimension}, {to_unit} is {target.dimension}"
        )
    number = _finite(value)
    si = _finite(number * source.to_si, "SI value")
    converted = _finite(si / target.to_si, "converted value")
    return {
        "value": number,
        "unit": source.symbol,
        "dimension": source.dimension,
        "si_value": si,
        "si_unit": SI_SYMBOL[source.dimension],
        "converted_value": converted,
        "converted_unit": target.symbol,
    }


def _quantity(obj: dict[str, Any], expected: str | None = None) -> tuple[float, Unit]:
    if not isinstance(obj, dict):
        raise EngineeringCheckError("quantity must be an object")
    u = unit(obj.get("unit", ""))
    if expected and u.dimension != expected:
        raise EngineeringCheckError(
            f"{obj.get('name', 'quantity')} must have dimension {expected}, got {u.dimension}"
        )
    return _finite(_finite(obj.get("value"), obj.get("name", "value")) * u.to_si, "SI quantity"), u


def formula(spec: dict[str, Any]) -> dict[str, Any]:
    kind = str(spec.get("kind", ""))
    q = spec.get("inputs") or {}
    if not isinstance(q, dict):
        raise EngineeringCheckError("formula inputs must be an object")
    if kind == "stress":
        force, _ = _quantity(q["force"], "force")
        area, _ = _quantity(q["area"], "area")
        if area <= 0:
            raise EngineeringCheckError("area must be positive")
        value, dimension, symbol = force / area, "pressure", "Pa"
    elif kind == "moment":
        force, _ = _quantity(q["force"], "force")
        length, _ = _quantity(q["length"], "length")
        value, dimension, symbol = force * length, "moment", "N*m"
    elif kind == "dc_power":
        voltage, _ = _quantity(q["voltage"], "voltage")
        current, _ = _quantity(q["current"], "current")
        value, dimension, symbol = voltage * current, "power", "W"
    elif kind == "three_phase_power":
        voltage, _ = _quantity(q["voltage"], "voltage")
        current, _ = _quantity(q["current"], "current")
        pf = _finite(q.get("power_factor", 1.0), "power_factor")
        if not 0 <= pf <= 1:
            raise EngineeringCheckError("power_factor must be between 0 and 1")
        value, dimension, symbol = math.sqrt(3) * voltage * current * pf, "power", "W"
    elif kind == "resistance":
        voltage, _ = _quantity(q["voltage"], "voltage")
        current, _ = _quantity(q["current"], "current")
        if current == 0:
            raise EngineeringCheckError("current must be nonzero")
        value, dimension, symbol = voltage / current, "resistance", "ohm"
    elif kind == "energy":
        power, _ = _quantity(q["power"], "power")
        time, _ = _quantity(q["time"], "time")
        value, dimension, symbol = power * time, "energy", "J"
    else:
        raise EngineeringCheckError(f"unsupported formula: {kind!r}")
    target = str(spec.get("to_unit") or symbol)
    converted = convert(value, symbol, target)
    return {"kind": kind, "dimension": dimension, "si_value": value, "si_unit": symbol,
            "value": converted["converted_value"], "unit": target}


def check(spec: dict[str, Any]) -> dict[str, Any]:
    kind = str(spec.get("kind", ""))
    name = str(spec.get("name") or kind or "check")
    if kind in {"range", "positive", "nonnegative", "ratio"}:
        value = _finite(spec.get("value"), name)
        if kind == "positive":
            passed, rule = value > 0, "> 0"
        elif kind == "nonnegative":
            passed, rule = value >= 0, ">= 0"
        else:
            low = _finite(spec["min"], "min") if "min" in spec else (0 if kind == "ratio" else -math.inf)
            high = _finite(spec["max"], "max") if "max" in spec else (1 if kind == "ratio" else math.inf)
            if kind == "range" and "min" not in spec and "max" not in spec:
                raise EngineeringCheckError("range requires at least one bound")
            if low > high:
                raise EngineeringCheckError("min must not exceed max")
            passed, rule = low <= value <= high, f"{low} <= value <= {high}"
        return {"name": name, "kind": kind, "passed": passed, "value": value, "rule": rule}
    if kind == "deflection_span":
        deflection = convert(spec["deflection"], spec["deflection_unit"], "m")["converted_value"]
        span = convert(spec["span"], spec["span_unit"], "m")["converted_value"]
        limit_ratio = _finite(spec.get("limit_ratio"), "limit_ratio")
        if span <= 0 or limit_ratio <= 0:
            raise EngineeringCheckError("span and limit_ratio must be positive")
        limit = _finite(span / limit_ratio, "deflection limit")
        ratio = None if deflection == 0 else _finite(span / abs(deflection), "span-to-deflection ratio")
        return {"name": name, "kind": kind, "passed": abs(deflection) <= limit,
                "deflection_m": deflection, "limit_m": limit,
                "ratio": ratio,
                "rule": f"abs(deflection) <= span/{limit_ratio:g}"}
    if kind == "compare":
        left = convert(spec["left_value"], spec["left_unit"], spec["right_unit"])["converted_value"]
        right = _finite(spec["right_value"], "right_value")
        op = spec.get("operator", "<=")
        ops = {"<": left < right, "<=": left <= right, ">": left > right, ">=": left >= right, "==": math.isclose(left, right, rel_tol=1e-9, abs_tol=0.0)}
        if op not in ops:
            raise EngineeringCheckError(f"unsupported operator: {op!r}")
        return {"name": name, "kind": kind, "passed": ops[op], "left": left,
                "right": right, "unit": unit(spec["right_unit"]).symbol, "rule": f"left {op} right"}
    raise EngineeringCheckError(f"unsupported check: {kind!r}")


def evaluate(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise EngineeringCheckError("input must be a JSON object")
    result: dict[str, Any] = {"ok": True, "quantities": [], "formulas": [], "checks": [], "errors": []}
    def items(section: str) -> list[Any]:
        entries = payload.get(section, [])
        if not isinstance(entries, list):
            result["errors"].append({"section": section, "error": "must be an array"})
            return []
        return entries

    for i, item in enumerate(items("quantities")):
        try:
            if not isinstance(item, dict):
                raise EngineeringCheckError("quantity must be an object")
            converted = convert(item["value"], item["unit"], item.get("to_unit") or SI_SYMBOL[unit(item["unit"]).dimension])
            converted["name"] = item.get("name") or f"quantity_{i}"
            result["quantities"].append(converted)
        except (EngineeringCheckError, KeyError) as exc:
            result["errors"].append({"section": "quantities", "index": i, "error": str(exc)})
    for section, fn in (("formulas", formula), ("checks", check)):
        for i, item in enumerate(items(section)):
            try:
                if not isinstance(item, dict):
                    raise EngineeringCheckError("entry must be an object")
                result[section].append(fn(item))
            except (EngineeringCheckError, KeyError) as exc:
                result["errors"].append({"section": section, "index": i, "error": str(exc)})
    result["ok"] = not result["errors"] and all(item.get("passed", True) for item in result["checks"])
    result["failed_checks"] = [item["name"] for item in result["checks"] if not item["passed"]]
    return result


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    try:
        if argv:
            payload = json.loads(argv[0])
        else:
            payload = json.load(sys.stdin)
        result = evaluate(payload)
    except (EngineeringCheckError, json.JSONDecodeError) as exc:
        result = {"ok": False, "errors": [{"section": "input", "error": str(exc)}]}
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0 if result.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
