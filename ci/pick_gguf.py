# Copyright 2026 Ta-Yoshua Lubuimi (DJO² IA). Licensed under the Apache License, Version 2.0.
"""Downloads the open weights of a dev model: pick_gguf.py MODEL DIR prints the main file and, for models that see, the projector."""
import sys

MODELS = {  # name -> (Hugging Face repository, sees images)
    "gpt-oss-20b": ("ggml-org/gpt-oss-20b-GGUF", False),
    "gemma-4-e4b": ("ggml-org/gemma-4-E4B-it-GGUF", True),
}
ORDER = ("mxfp4", "q4_k_m", "q4_0", "q4", "q5", "q8_0")


def choose(files, sees):
  """The smallest good quantisation of the main weights (never a draft model) and the smallest projector."""
  low = [f for f in files if f.lower().endswith(".gguf") and not any(w in f.lower() for w in ("eagle", "draft", "mtp", "-of-"))]
  proj = sorted((f for f in low if "mmproj" in f.lower()), key=lambda f: ("q8" not in f.lower(), f))
  main = [f for f in low if "mmproj" not in f.lower()]
  for want in ORDER:
    hit = sorted(f for f in main if want in f.lower())
    if hit:
      return hit[0], (proj[0] if sees and proj else None)
  raise SystemExit(f"no usable weights in {files}")


if __name__ == "__main__":
  from huggingface_hub import HfApi, hf_hub_download
  repo, sees = MODELS[sys.argv[1]]
  main, proj = choose(HfApi().list_repo_files(repo), sees)
  if sees and not proj:
    raise SystemExit("no projector: the model would run blind")
  for f in (main, proj):
    if f:
      print(hf_hub_download(repo, f, local_dir=sys.argv[2]))
