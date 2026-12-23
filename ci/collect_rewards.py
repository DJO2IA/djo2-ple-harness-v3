# Copyright 2026 Ta-Yoshua Lubuimi (DJO² IA). Licensed under the Apache License, Version 2.0.
"""Collects dev-set rewards from finished dev-artifacts runs into evaluation/results.jsonl and prints a comparison.

One record per (run, attempt, task); running it again adds nothing twice. It keeps only task, reward, status, seconds and
error counts. Grader output that older job logs contain is neither stored nor printed.
Usage: python3 ci/collect_rewards.py [--runs N] [--repo owner/name]   (needs the `gh` CLI)
"""
import argparse, hashlib, json, math, os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "evaluation", "results.jsonl")
RESULT = re.compile(r"^\S+Z\s+([a-z0-9][a-z0-9-]+)\s+(\d+\.\d+|-)\s+(.+?)\s+\((\d+) s\)\s*$")
GAVE_UP = "model gave up"
RETRYABLE = "log not available"
UPSTREAM = re.compile(r"upstream calls: (\d+) answered, \d+ refused")


def gh(path):
  r = subprocess.run(["gh", "api", path], capture_output=True, text=True)
  return r.stdout if r.returncode == 0 else ""


def harness_id(repo, sha, cache={}):
  """Short hash of the agent code at a commit: commits that only add artifacts or CI changes are the same harness."""
  if sha not in cache:
    tree = json.loads(gh(f"repos/{repo}/git/trees/{sha}") or "{}").get("tree", [])
    blobs = sorted(f["path"] + f["sha"] for f in tree if f["path"] in ("serve.py", "harness.py", "engineering_checks.py", "taskbridge.py", "submission.yaml", "requirements.txt"))
    cache[sha] = hashlib.sha256("".join(blobs).encode()).hexdigest()[:8] if blobs else "unknown"
  return cache[sha]


def parse(log, task):
  """Returns reward (None if the run is not valid), status, seconds and error counts of one job log."""
  rec = {"reward": None, "status": "no result line", "seconds": None}
  for line in log.splitlines():
    m = RESULT.match(line)
    if m and m.group(1) == task:
      ok = m.group(3) == "ok" and m.group(2) != "-"
      rec = {"reward": float(m.group(2)) if ok else None, "status": m.group(3)[:80], "seconds": int(m.group(4))}
  # ci/noauth_shim.py counts the upstream calls, the start-up probe included: with one answer at most the agent got none,
  # so a graded 0.0 measures the dead endpoint and not the harness (run 50115584056)
  calls = UPSTREAM.findall(log)
  if rec["reward"] is not None:
    if not math.isfinite(rec["reward"]) or not 0.0 <= rec["reward"] <= 1.0:
      rec["reported_reward"], rec["reward"], rec["status"] = rec["reward"], None, "reward outside [0, 1]"
    elif not calls:
      # without the shim's counter nothing shows the model answered at all: keep the number, do not count it
      rec["reported_reward"], rec["reward"], rec["status"] = rec["reward"], None, "upstream count missing"
    elif int(calls[-1]) <= 1:
      rec["reported_reward"], rec["reward"], rec["status"] = rec["reward"], None, "upstream answered no agent call"
  if calls:
    rec["upstream_answered"] = int(calls[-1])
  rec["model_errors"] = log.count("model call failed (")
  rec["model_gave_up"] = GAVE_UP in log or "harness error after its summary" in log
  return rec


def summary(records):
  """Mean per harness version: repeats of a task are averaged first, then the tasks."""
  by = {}
  for r in records:
    if r["reward"] is not None:
      by.setdefault(r["harness"], {}).setdefault(r["task"], []).append(r["reward"])
  return {k: {t: sum(v) / len(v) for t, v in tasks.items()} for k, tasks in by.items()}


def compare(a, b):
  """Mean difference b - a over the tasks both versions have; None without a common task."""
  both = sorted(set(a) & set(b))
  return (len(both), sum(b[t] - a[t] for t in both) / len(both)) if both else None


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--runs", type=int, default=30)
  ap.add_argument("--repo", default="DJO2IA/djo2-ple-harness-v3")
  a = ap.parse_args()
  records = [json.loads(l) for l in open(OUT)] if os.path.exists(OUT) else []
  # GitHub drops old logs: what is stored here stays. A record whose log was not available yet is fetched again
  # and replaced, never counted twice.
  retry = {(r["run"], r["attempt"], r["task"]): i for i, r in enumerate(records) if r.get("status") == RETRYABLE}
  seen = {(r["run"], r["attempt"], r["task"]) for r in records} - set(retry)
  listing = json.loads(gh(f"repos/{a.repo}/actions/workflows/dev-artifacts.yml/runs?status=completed&per_page={a.runs}") or "{}")
  if "workflow_runs" not in listing:
    sys.exit("cannot list the runs (GitHub access)")
  new = 0
  for run in listing["workflow_runs"]:
    for attempt in range(1, run["run_attempt"] + 1):
      jobs = json.loads(gh(f"repos/{a.repo}/actions/runs/{run['id']}/attempts/{attempt}/jobs?per_page=100") or "{}")
      for job in jobs.get("jobs", []):
        m = re.fullmatch(r"run \((.+)\)", job["name"])
        if not m or (run["id"], attempt, m.group(1)) in seen or job.get("run_attempt", attempt) != attempt:
          continue
        log = gh(f"repos/{a.repo}/actions/jobs/{job['id']}/logs")
        rec = {"run": run["id"], "attempt": attempt, "task": m.group(1), "branch": run["head_branch"],
               "sha": run["head_sha"], "harness": harness_id(a.repo, run["head_sha"]), "date": job["started_at"], "job": job["conclusion"], **parse(log, m.group(1))}
        if not log:
          rec["status"] = RETRYABLE
        key = (run["id"], attempt, m.group(1))
        if key in retry:
          if rec["status"] == RETRYABLE:
            seen.add(key); continue
          records[retry.pop(key)] = rec
        else:
          records.append(rec)
        seen.add(key); new += 1
  records.sort(key=lambda r: (r["date"] or "", r["task"]))
  os.makedirs(os.path.dirname(OUT), exist_ok=True)
  with open(OUT, "w") as f:
    f.writelines(json.dumps(r, sort_keys=True) + "\n" for r in records)
  print(f"{new} new record(s), {len(records)} in total, {sum(r['reward'] is not None for r in records)} valid")
  for harness, tasks in summary(records).items():
    print(f"harness {harness}: {len(tasks)} task(s), mean {sum(tasks.values()) / len(tasks):.4f}")


if __name__ == "__main__":
  main()
