# Copyright 2026 Ta-Yoshua Lubuimi (DJO² IA). Licensed under the Apache License, Version 2.0.
"""Competition autopilot: keeps the dev evaluation going without a person or an assistant session.

Runs from the default branch (main), so it never touches the hashed files of the entry branch.
1. A finished dev-artifacts run on the entry branch whose jobs died of runner infrastructure (shutdown signal,
   lost communication) is re-run once (failed jobs only). Task failures of the agent itself are left alone.
2. STATUS.md: per run, how many tasks finished, failed or are still waiting; rewards come from ci/collect_rewards.py.
It never dispatches new runs, never changes the entry branch and never prints grader output.
Usage: python3 ci/autopilot.py --repo owner/name --branch entry/gemini-vision-r2 [--dry-run]
"""
import argparse, json, subprocess, sys, datetime

MIN_TASKS = 10
INFRA = ("The runner has received a shutdown signal", "lost communication with the server", "The hosted runner lost communication")


def gh(*args, check=False):
  r = subprocess.run(["gh", "api", *args], capture_output=True, text=True)
  if check and r.returncode:
    raise RuntimeError(r.stderr.strip()[:300])
  return r.stdout if r.returncode == 0 else ""


def infra_failure(repo, job):
  if job.get("conclusion") not in ("failure", "cancelled"):
    return False
  notes = " ".join(n.get("message", "") for n in json.loads(gh(f"repos/{repo}/check-runs/{job['id']}/annotations") or "[]"))
  log = gh(f"repos/{repo}/actions/jobs/{job['id']}/logs")
  return any(m in notes or m in log[-20000:] for m in INFRA)


def jobs_of(repo, run_id):
  out, page = [], 1
  while True:
    j = json.loads(gh(f"repos/{repo}/actions/runs/{run_id}/jobs?per_page=100&page={page}") or "{}").get("jobs", [])
    out += j
    if len(j) < 100:
      return out
    page += 1


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--repo", required=True)
  ap.add_argument("--branch", required=True)
  ap.add_argument("--dry-run", action="store_true")
  a = ap.parse_args()
  since = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=4)).strftime("%Y-%m-%d")
  runs = json.loads(gh(f"repos/{a.repo}/actions/workflows/dev-artifacts.yml/runs?branch={a.branch}&created=>={since}&per_page=30") or "{}").get("workflow_runs", [])
  lines = [f"# Dev evaluation status ({datetime.datetime.now(datetime.timezone.utc):%Y-%m-%d %H:%M} UTC)", "",
           f"Branch `{a.branch}`. Written by ci/autopilot.py every two hours.", "",
           "| Run | Attempt | State | Tasks done | Failed | Waiting/running | Action |", "|---|---|---|---|---|---|---|"]
  for run in runs:
    jobs = [j for j in jobs_of(a.repo, run["id"]) if j["name"].startswith("run (")]
    done = sum(j["conclusion"] == "success" for j in jobs)
    failed = [j for j in jobs if j["conclusion"] in ("failure", "cancelled")]
    open_ = sum(j["status"] != "completed" for j in jobs)
    action = ""
    # Only full runs (at least MIN_TASKS tasks) are worth a second attempt; smoke tests are not.
    if run["status"] == "completed" and run["run_attempt"] == 1 and failed and len(jobs) >= MIN_TASKS:
      infra = [j["name"] for j in failed if infra_failure(a.repo, j)]
      if infra:
        action = "re-run failed jobs (infrastructure: " + ", ".join(n[5:-1] for n in infra) + ")"
        if not a.dry_run:
          gh("-X", "POST", f"repos/{a.repo}/actions/runs/{run['id']}/rerun-failed-jobs", check=True)
    lines.append(f"| {run['id']} | {run['run_attempt']} | {run['status']}/{run.get('conclusion') or '-'} | {done} | {len(failed)} | {open_} | {action} |")
  print("\n".join(lines))
  with open("STATUS.md", "w") as f:
    f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
  sys.exit(main())
