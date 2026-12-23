# Copyright 2026 Ta-Yoshua Lubuimi (DJO² IA). Licensed under the Apache License, Version 2.0.
"""Writes a LiteLLM proxy config that serves the model name `gpt-oss-120b` (the entry's google-cloud model)
from free gpt-oss-120b endpoints, for local dev-set runs only. The official evaluation uses Google's own proxy.

Always included: OVH AI Endpoints anonymous access (no key). Optional, if the secret is set:
CEREBRAS_API_KEY, SCALEWAY_API_KEY (free quota).
Keyed upstreams are probed before each run and dropped on 401/402/403/404/410 (Cerebras answered 402 on 10.12.2026).
Left out after tests: Groq (free tier allows only ~8k tokens per minute, far below one agent request), NVIDIA (gpt-oss-120b retired there, 410), SambaNova (asks for a payment method, 402),
HF Inference Providers (free credits run out, 402).
No upstream that may train on prompts (dataset terms: no training, fine-tuning or distillation).
Judge aliases (`claude-opus-5-5-judge`, `gpt-oss-120b-judge`) go to the same model: local dev scores are an
approximation; the leaderboard regrades every artifact with its own judge.
"""
import json, os, sys, urllib.request, urllib.error

UPSTREAMS = [  # (env var for key or None, litellm model, api_base)
    (None, "openai/gpt-oss-120b", "http://127.0.0.1:4100/v1"),  # ci/noauth_shim.py -> OVH anonymous
    ("CEREBRAS_API_KEY", "openai/gpt-oss-120b", "https://api.cerebras.ai/v1"),
    ("SCALEWAY_API_KEY", "openai/gpt-oss-120b", "https://api.scaleway.ai/v1"),
]
NAMES = ["gpt-oss-120b", "gpt-oss-120b-judge", "claude-opus-5-5-judge"]


# Answers that mean "this key will not be served for free" (seen live 10.12.2026: Cerebras 402 "Payment required ...
# Visit your billing tab" on every call, so half of all requests failed and every task scored 0).
DEAD = {401, 402, 403, 404, 410}


def probe(env, model, base):
  """One 1-token request per keyed upstream before the run; drop it on a billing/auth/retired answer."""
  if not env:
    return True  # anonymous OVH goes through the shim, which handles its own rate limits
  body = json.dumps({"model": model.split("/", 1)[1], "messages": [{"role": "user", "content": "ok"}], "max_tokens": 1}).encode()
  req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=body, method="POST",
                               headers={"content-type": "application/json", "authorization": "Bearer " + os.environ[env]})
  try:
    urllib.request.urlopen(req, timeout=30).read()
    return True
  except urllib.error.HTTPError as e:
    if e.code in DEAD:
      print(f"dropping {base.split('/')[2]}: HTTP {e.code}", file=sys.stderr)
      return False
    return True  # 429 / 5xx are transient: keep it, retries absorb them
  except Exception:
    return True


LOCAL = os.environ.get("DJO2_LOCAL_MODEL", "")  # e.g. gpt-oss-20b served by llama.cpp on this runner (owner decision 22.12.2026, dev only)


GEMINI = os.environ.get("DJO2_GEMINI_MODEL", "")  # e.g. gemini-4-hydrogen through Google AI Studio, limited by ci/budget_proxy.py


def gemini_config(model):
  """The entry's Gemini model plus the judge names of the task verifiers, all on the same Google AI Studio key. Local
  grades are an approximation: Google's leaderboard judges with its own model."""
  if not os.environ.get("GEMINI_API_KEY"):
    sys.exit("GEMINI_API_KEY is missing: add it as a repository secret (Settings > Secrets and variables > Actions)")
  # one try per call here: retries belong to the harness, and each one counts against the budget
  p = {"model": f"gemini/{model}", "api_key": "os.environ/GEMINI_API_KEY", "timeout": 1780, "stream_timeout": 1780, "num_retries": 0}
  return {
      "model_list": [{"model_name": n, "litellm_params": dict(p), "model_info": {"supports_xhigh_reasoning_effort": True}}
                     for n in (model, f"{model}-judge", "claude-opus-5-5-judge")],
      "router_settings": {"num_retries": 0, "disable_cooldowns": True},
      "litellm_settings": {"drop_params": True, "request_timeout": 1780, "num_retries": 0},
      "general_settings": {"master_key": "os.environ/MODEL_PROXY_KEY"},
  }


def deployments():
  if LOCAL:
    # Only the model on this runner, through ci/noauth_shim.py (counts complete answers). No provider, no key, no cost.
    return [{"model": "openai/" + LOCAL, "api_base": "http://127.0.0.1:4100/v1", "api_key": "none", "timeout": 1800, "stream_timeout": 1800}]
  out = []
  for env, model, base in UPSTREAMS:
    if env and not os.environ.get(env):
      continue
    if env and env not in os.environ.get("DJO2_FREE_KEYS", "").split(","):
      # zero-spend gate: a key may belong to an account that bills, and a probe cannot tell free from paid use
      print(f"skipping {base.split('/')[2]}: {env} is not listed as free in DJO2_FREE_KEYS", file=sys.stderr)
      continue
    if os.environ.get("DJO2_SKIP_UPSTREAM_PROBE") != "1" and not probe(env, model, base):
      continue
    params = {"model": model, "api_base": base, "api_key": f"os.environ/{env}" if env else "none",
              "timeout": 850, "stream_timeout": 850}  # longer than the shim's queue wait (600 s)
    out.append(params)
  return out


def judge_params(name, params):
  """Local runs only: the task verifiers' judge aliases reach the same slow local model (about 7 output tokens/s on the runner),
  and a verifier gives up after 840 s for all its gradings (run 51101613743: "judge timed out"). gpt-oss then reasons briefly
  for the judge, so grading fits. The harness's own calls are unchanged. Google's leaderboard uses its own judge."""
  p = dict(params)
  if LOCAL and name.endswith("-judge"):
    p["extra_body"] = {"chat_template_kwargs": {"reasoning_effort": "low"}, "reasoning_effort": "low"}
  return p


def main(path):
  if GEMINI:
    with open(path, "w") as f:
      json.dump(gemini_config(GEMINI), f, indent=1)
    print(f"1 upstream: Google AI Studio {GEMINI} (dev measurement, limited by ci/budget_proxy.py)")
    return
  deps = deployments()
  if not deps:
    sys.exit("zero-spend gate: no free upstream, nothing is started")
  cfg = {
      "model_list": [{"model_name": n, "litellm_params": judge_params(n, p)} for n in NAMES for p in deps],
      # no cooldowns: one upstream with a bogus rate-limit reset (a timestamp read as seconds) must never lock the
      # only route for days; rate limits are absorbed by the pacing in ci/noauth_shim.py; few retries here, they would only lengthen its queue
      "router_settings": {"routing_strategy": "simple-shuffle", "num_retries": 1, "retry_after": 10,
                          "disable_cooldowns": True},
      "litellm_settings": {"drop_params": True, "request_timeout": 850, "num_retries": 1},
      "general_settings": {"master_key": "os.environ/MODEL_PROXY_KEY"},
  }
  with open(path, "w") as f:
    json.dump(cfg, f, indent=1)  # JSON is valid YAML
  if LOCAL:
    print(f"1 upstream: local llama.cpp {LOCAL} on this runner (served under the entry's model name; dev measurement only)")
    return
  print(f"{len(deps)} upstream(s): " + ", ".join(("ovh-anonymous" if "4100" in p["api_base"] else p["api_base"].split("/")[2]) for p in deps))


if __name__ == "__main__":
  main(sys.argv[1])
