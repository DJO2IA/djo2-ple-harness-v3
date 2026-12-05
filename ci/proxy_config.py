# Copyright 2026 Ta-Yoshua Lubuimi (DJO² IA). Licensed under the Apache License, Version 2.0.
"""Writes a LiteLLM proxy config that serves the model name `gpt-oss-120b` (the entry's google-cloud model)
from free gpt-oss-120b endpoints, for local dev-set runs only. The official evaluation uses Google's own proxy.

Always included: OVH AI Endpoints anonymous access (no key). Optional, if the secret is set:
NVIDIA_API_KEY, GROQ_API_KEY, CEREBRAS_API_KEY,
SAMBANOVA_API_KEY (free tier, never a card), SCALEWAY_API_KEY (free quota), HF_TOKEN (HF Inference Providers credits).
No upstream that may train on prompts (dataset terms: no training, fine-tuning or distillation).
Judge aliases (`claude-opus-5-5-judge`, `gpt-oss-120b-judge`) go to the same model: local dev scores are an
approximation; the leaderboard regrades every artifact with its own judge.
"""
import json, os, sys

UPSTREAMS = [  # (env var for key or None, litellm model, api_base)
    (None, "openai/gpt-oss-120b", "http://127.0.0.1:4100/v1"),  # ci/noauth_shim.py -> OVH anonymous
    ("NVIDIA_API_KEY", "openai/openai/gpt-oss-120b", "https://integrate.api.nvidia.com/v1"),
    ("GROQ_API_KEY", "openai/openai/gpt-oss-120b", "https://api.groq.com/openai/v1"),
    ("CEREBRAS_API_KEY", "openai/gpt-oss-120b", "https://api.cerebras.ai/v1"),
    ("SAMBANOVA_API_KEY", "openai/gpt-oss-120b", "https://api.sambanova.ai/v1"),
    ("SCALEWAY_API_KEY", "openai/gpt-oss-120b", "https://api.scaleway.ai/v1"),
    ("HF_TOKEN", "openai/openai/gpt-oss-120b", "https://router.huggingface.co/v1"),  # HF Inference Providers (free monthly credits)
]
NAMES = ["gpt-oss-120b", "gpt-oss-120b-judge", "claude-opus-5-5-judge"]


def deployments():
  out = []
  for env, model, base in UPSTREAMS:
    if env and not os.environ.get(env):
      continue
    params = {"model": model, "api_base": base, "api_key": f"os.environ/{env}" if env else "none",
              "timeout": 900, "stream_timeout": 900}
    out.append(params)
  return out


def main(path):
  deps = deployments()
  cfg = {
      "model_list": [{"model_name": n, "litellm_params": dict(p)} for n in NAMES for p in deps],
      # no cooldowns: one upstream with a bogus rate-limit reset (a timestamp read as seconds) must never lock the
      # only route for days; rate limits are absorbed by retries here and by backoff in ci/noauth_shim.py
      "router_settings": {"routing_strategy": "simple-shuffle", "num_retries": 10, "retry_after": 20,
                          "disable_cooldowns": True},
      "litellm_settings": {"drop_params": True, "request_timeout": 900, "num_retries": 8},
      "general_settings": {"master_key": "os.environ/MODEL_PROXY_KEY"},
  }
  with open(path, "w") as f:
    json.dump(cfg, f, indent=1)  # JSON is valid YAML
  print(f"{len(deps)} upstream(s): " + ", ".join(("ovh-anonymous" if "4100" in p["api_base"] else p["api_base"].split("/")[2]) for p in deps))


if __name__ == "__main__":
  main(sys.argv[1])
