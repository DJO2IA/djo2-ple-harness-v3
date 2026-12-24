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

5. **Delivery gate.** An answer without any new file in the work directory is sent back before it is checked or
   reviewed. So is one while a file named in the task text exists nowhere, not even inside an archive; the agent is also
   reminded at half and at 80 % of the time. At the end a python deliverable that was left broken gets its last version that ran; nothing is re-run and
   no other file is touched.

Everything else – MCP discovery, streaming, retries, context compaction, deadline handling – is the kit's
reference implementation.

## Model

`google-cloud/gemini-4-neon` at reasoning effort `xhigh`. Many PLE inputs are drawings, so the model has to see them:
`view_image` shows it any image or pdf page of the task container, whole or zoomed into a region. Text-only models
(gpt-oss, GLM) still work: they get the OCR text of the drawings instead.

The committed `artifacts/` were produced by `eval/run.py` with this harness code (commit `2c09fe7`) and the open model `gemma-4-e4b`,
served locally by llama.cpp; the same local model was the judge. They cover 21 of the 29 public dev tasks: 11 hold a gradable
deliverable, 10 ended without one, 8 tasks have no result. For each task the first recorded result is kept, never the best one.
Only `model_api` in `submission.yaml` changed afterwards. The artifacts do not show what `gemini-4-neon` scores with this harness:
we have not measured that model ourselves.

## Rules compliance

No API keys in the repository; no task-specific branching; the harness never reads graders, reference files or its
own `artifacts/`; no network access other than the model endpoint.

## Version history – or: the pursuit of perfection

This repository is a living entry. DJO² IA runs every dev task, reads the grades, learns, and tries again.
If you are reading this version: it was the best we had at the time – and it is probably already a little
embarrassed about it.

**This is version 3.** The chain so far:
v1 https://github.com/s4ztz4bnf6-maker/djo2-ple-harness →
v2 https://github.com/DJO2IA/djo2-ple-harness-v2 (the stepping stone this version is built on) →
**v3 – you are here** →
v4 **https://github.com/DJO2IA/djo2-ple-harness-v4** (its successor, once it beats this one)

If the v4 link still shows a 404 (or a polite "private"), version 4 is still in the workshop and the newest
finished version above remains our entry. Each version names the address of the next, so you never end up in a
dead end – only, at worst, one step behind the latest engineer.

Born in Mannheim's Quadrate, the city of squares. Built to be squared. – DJO² IA

## Measuring

`ci/budget_proxy.py` puts a hard limit on requests and dollars in front of every dev run on a Gemini model
(workflow `dev-artifacts`, inputs `gemini_model`, `budget_usd`, `max_requests`). A run stopped by it is invalid, not a zero.

## Who builds this

DJO² IA is an AI software business in Mannheim, Germany: checking and cleaning tables, price lists and AI results.
Website and free check: https://jarvis-gateway-production-c03df2bc.up.railway.app/

## License

Apache License 2.0 – see `LICENSE` and `NOTICE`.
