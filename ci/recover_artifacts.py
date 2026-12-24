# Copyright 2026 Ta-Yoshua Lubuimi (DJO² IA). Licensed under the Apache License, Version 2.0.
"""Reduce one job's download to the single task that job ran, and refuse anything else.

Every job of dev-artifacts.yml packed the whole artifacts/ folder, so older results of other harness versions travelled along.
Usage: recover_artifacts.py <download>/entry/artifacts <task> <expected model>
Prints the harness digest. Exit 1: the job left no result of its own.
"""
import json, pathlib, shutil, sys

root, task, model = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
try:
    m = json.loads((root / "manifest.json").read_text())
except (OSError, ValueError):
    sys.exit("no manifest")
entry, harness = m.get("tasks", {}).get(task), m.get("harness") or {}
if harness.get("model_api") != f"openai-compatible/{model}":
    sys.exit(f"the manifest names {harness.get('model_api')}: this job exported nothing itself")
if not entry or not (root / task).is_dir():
    sys.exit("the job's own task is missing")
if entry.get("tree") != harness.get("tree"):
    sys.exit("the task folder comes from another harness version")
for p in root.iterdir():
    if p.is_dir() and p.name != task:
        shutil.rmtree(p)
print(harness["tree"])
