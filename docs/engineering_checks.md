# Deterministic engineering gate

Run the gate before accepting any numeric engineering deliverable:

```bash
python3 engineering_checks.py '{
  "quantities": [{"name":"load","value":125,"unit":"kN","to_unit":"N"}],
  "formulas": [{
    "kind":"stress",
    "inputs":{"force":{"value":125,"unit":"kN"},"area":{"value":2500,"unit":"mm2"}},
    "to_unit":"MPa"
  }],
  "checks": [
    {"kind":"deflection_span","name":"serviceability","deflection":12,"deflection_unit":"mm","span":6,"span_unit":"m","limit_ratio":250},
    {"kind":"ratio","name":"efficiency","value":0.92}
  ]
}'
```

Exit code `0` means every input was understood and every check passed. Exit
code `2` means at least one check failed or a unit/formula was unsupported.
Unknown dimensions fail closed; the tool never guesses a conversion.

This module verifies arithmetic dimensions and explicit plausibility rules. It
does not select a design code, infer a safety factor, or certify compliance.
Those values must come from the task and be recorded in the requirements
ledger.

## Verification command

Run `python3 -m unittest -v tests/test_engineering_checks.py` together with `python3 tests/test_agent_loop.py`. The branch kit workflow runs both suites before the official mock `kit check`.
