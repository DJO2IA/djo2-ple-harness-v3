# DJO² IA · PLE Harness

<p><img src="https://raw.githubusercontent.com/s4ztz4bnf6-maker/longtail-sentinel/main/assets/djodjo-ia-logo.png" alt="DJODJO IA" width="64"></p>

Agent harness for **Physical-Engineering's Last Exam (PLE)**, the Google agent-harness competition on Kaggle.
Built by **DJODJO IA** (DJO² IA Autonomous Holdings LLC, Mannheim) on top of the `custom-openai` reference
harness from the [PLE Competition Kit](https://github.com/google-research/ple) (Apache-2.0).

## What DJO² adds

PLE scores each deliverable as `s = 0.4·p + 0.6·G·O'`: the fraction of constraints met, gated by *all* hard
constraints, times how far the objective was optimised. The harness is built around that:

1. **Ledger first.** Before designing, the model writes a requirements ledger (`/tmp/djo2_ledger.md`, outside the
   work directory): every deliverable with exact path and format, every constraint, which ones are hard
   (safety, code compliance, feasibility), the objective, units and governing codes.
2. **Gate, then optimise.** Hard constraints must hold with a documented margin before the objective is pushed
   toward its best feasible value – a compliant-but-unoptimised design leaves 60 % of the credit unused.
3. **Engineering discipline.** All numbers computed with code, explicit units, an independent cross-check for each
   key result, conservative choices for safety-relevant assumptions.
4. **Verification gate.** When the model first answers without tools, the harness asks for one verification pass
   against the ledger – files exist at the exact path and open, hard constraints re-computed from the final values,
   cross-file consistency – and lets it fix what fails before the answer is final (`DJO2_VERIFY=0` disables,
   `DJO2_VERIFY_MIN_SEC` sets the time it needs before the wrap-up window).

Everything else – MCP discovery, streaming, retries, context compaction, deadline handling – is the kit's
reference implementation.

## Model

`google-cloud/gpt-oss-120b` – an open-weight model with a strong cost profile, which matters because the final
ranking uses the performance/cost Pareto frontier.

## Rules compliance

No API keys in the repository; no task-specific branching; the harness never reads graders, reference files or its
own `artifacts/`; no network access other than the model endpoint.

## Version history

V6 is a development candidate, not a verified submission. Its goal is robust, constraint-first engineering and complete deliverables under the official evaluator contract.

- [V1](https://github.com/s4ztz4bnf6-maker/djo2-ple-harness)
- [V2](https://github.com/DJO2IA/djo2-ple-harness-v2)
- [V3](https://github.com/DJO2IA/djo2-ple-harness-v3)
- [V4 historical reference](https://github.com/DJO2IA/djo2-ple-harness-v4) (availability not verified)
- [V5 development](https://github.com/DJO2IA/djo2-ple-harness-v3/tree/djo2/ple-v5-development)
- [V6 development](https://github.com/DJO2IA/djo2-ple-harness-v3/tree/djo2/ple-v6-development)
- [V7 successor development](https://github.com/DJO2IA/djo2-ple-harness-v3/tree/djo2/ple-v7-development) (experimental)

V6 uses only the evaluator-selected sponsored model during competition runs. External routers and persistent external task storage are excluded. Local development must respect the owner's zero-spend policy; do not start a billable proxy without authorization.

Release gates: official kit checks, all 29 public development tasks, artifact validation, one immutable commit containing the harness and matching artifacts, and Kaggle submission confirmation. No score or readiness is claimed before these gates pass.

## License

Apache License 2.0 – see `LICENSE` and `NOTICE`.
