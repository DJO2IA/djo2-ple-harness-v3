# Copyright 2026 Ta-Yoshua Lubuimi (DJO² IA). Licensed under the Apache License, Version 2.0.
"""Front proxy for dev runs on a Gemini model: a hard limit on requests and money, per task.

Every completion call is counted and priced from the usage the model reports (list price, no cache discount, so the
estimate is never too low). A call is refused before it is sent when its worst case could pass the budget. The first refusal
writes /tmp/shim.dead, and the CI job then stops the run: invalid, not a zero. Messages pass through unchanged: Gemini
refuses a tool loop whose thought signatures were removed (ci/sanitize_proxy.py would strip them).

Budget 0 means free tier: only models Google lists with a free tier, and a small number of requests.
"""
import http.client, json, os, re, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# USD per million tokens (input, output), read 23.12.2026; check https://ai.google.dev/gemini-api/docs/pricing before a paid run
PRICES = {"gemini-4-neon": (3.0, 15.0), "gemini-4-hydrogen": (1.5, 7.5)}
FREE_TIER = {"gemini-4-hydrogen"}
# A picture is billed by its tokens, not by its base64 text. Meant as an upper bound per picture; compare it with the usage of the first real call.
IMAGE_TOKENS = 6000
IMAGE_DATA = re.compile(r"data:image/[a-z0-9+.-]+;base64,[A-Za-z0-9+/]+={0,2}", re.I | re.ASCII)


def input_estimate(req, size):
  """Discount only inline images in typed chat content, never quoted examples."""
  messages = req.get("messages") if isinstance(req, dict) else None
  if not isinstance(messages, list):
    return size / 3
  pictures = 0
  for message in messages:
    parts = message.get("content") if isinstance(message, dict) else None
    if not isinstance(parts, list):
      continue
    for part in parts:
      if not isinstance(part, dict) or part.get("type") != "image_url":
        continue
      image = part.get("image_url")
      url = image.get("url") if isinstance(image, dict) else None
      if isinstance(url, str) and IMAGE_DATA.fullmatch(url):
        size -= len(url)
        pictures += 1
  return size / 3 + pictures * IMAGE_TOKENS


DEAD_FILE = os.environ.get("SHIM_DEAD_FILE", "/tmp/shim.dead")


class Budget:
  def __init__(self, model, usd, requests, gap=0.0, dead_file=DEAD_FILE):
    if model not in PRICES:
      raise SystemExit(f"no price known for {model}: add it to PRICES first")
    if usd <= 0 and model not in FREE_TIER:
      raise SystemExit(f"{model} has no free tier: set a budget in USD, or use {', '.join(sorted(FREE_TIER))}")
    if requests < 1:
      raise SystemExit("the request limit must be at least 1")
    self.price, self.usd, self.requests, self.gap, self.dead_file = PRICES[model], usd, requests, gap, dead_file
    self.sent, self.spent, self.held, self.next, self.lock = 0, 0.0, 0.0, 0.0, threading.Lock()
    self.answered = 0

  def cost(self, tokens_in, tokens_out):
    return (tokens_in * self.price[0] + tokens_out * self.price[1]) / 1e6

  def admit(self, body):
    """Seconds to wait and the amount held for this call, or None if it is refused."""
    req = None
    try:
      req = json.loads(body)
      out = int(req.get("max_completion_tokens") or req.get("max_tokens") or 65536)
    except (ValueError, TypeError, AttributeError):
      out = 65536
    worst = self.cost(input_estimate(req, len(body)), out)
    with self.lock:
      why = None
      if self.sent >= self.requests:
        why = f"request limit {self.requests} reached"
      elif self.usd > 0 and self.spent + self.held + worst > self.usd:
        why = f"budget {self.usd:.2f} USD: {self.spent:.2f} spent, {self.held:.2f} held, next call up to {worst:.2f}"
      if why:
        if not os.path.exists(self.dead_file):
          with open(self.dead_file, "w") as f:
            f.write(why + "\n")
        self.say(why); return None
      self.sent += 1; self.held += worst
      at = max(time.time(), self.next); self.next = at + self.gap
      return max(0.0, at - time.time()), worst

  def settle(self, held, usage):
    """Replaces the held worst case by the reported usage; without a report the worst case stays charged."""
    with self.lock:
      self.held -= held
      self.spent += self.cost(usage[0], usage[1]) if usage else held
      self.answered += bool(usage and usage[1])
      self.say(f"call {self.sent}/{self.requests}: tokens {usage or 'not reported'}")
      # same wording as ci/noauth_shim.py: the reward collector needs it to tell a real zero from a dead endpoint
      sys.stderr.write(f"upstream calls: {self.answered} answered, {self.sent - self.answered} refused or failed\n"); sys.stderr.flush()

  def say(self, text):
    sys.stderr.write(f"budget: {text}; list price so far {self.spent:.3f} USD\n"); sys.stderr.flush()


def usage_of(data):
  """(input, output) tokens from a JSON reply or from the last usage chunk of an SSE stream. None if there is none."""
  found = None
  text = data.decode("utf-8", "replace")
  parts = [l[5:].strip() for l in text.splitlines() if l.startswith("data:")] or [text]
  for p in parts:
    if '"usage"' not in p:
      continue
    try:
      u = json.loads(p).get("usage")
    except (ValueError, AttributeError):
      continue
    if isinstance(u, dict) and (u.get("prompt_tokens") or u.get("completion_tokens")):
      i, o, t = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0), int(u.get("total_tokens") or 0)
      found = (i, max(o, t - i))  # reasoning tokens some routes report only in the total
  return found


class H(BaseHTTPRequestHandler):
  protocol_version = "HTTP/1.1"
  budget, up_port = None, 4001

  def log_message(self, *a):
    pass

  def _go(self, method):
    body = self.rfile.read(int(self.headers.get("content-length") or 0)) if method == "POST" else None
    held = None
    if method == "POST":  # every POST can cost money, whatever its path
      slot = self.budget.admit(body)
      if slot is None:
        msg = b'{"error":{"message":"DJO2 dev budget used up","type":"budget"}}'
        self.send_response(402); self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(msg))); self.end_headers(); self.wfile.write(msg); return
      time.sleep(slot[0]); held = slot[1]
    hdrs = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "content-length", "connection", "accept-encoding")}
    conn, seen, status = http.client.HTTPConnection("127.0.0.1", self.up_port, timeout=1800), b"", 0
    try:
      try:
        conn.request(method, self.path, body=body, headers=hdrs); r = conn.getresponse()
      except OSError:
        self.send_error(502); return
      status = r.status
      self.send_response(r.status)
      for k, v in r.getheaders():
        if k.lower() not in ("transfer-encoding", "connection", "content-length"):
          self.send_header(k, v)
      self.send_header("transfer-encoding", "chunked"); self.end_headers()
      while True:
        chunk = r.read1(65536)
        if not chunk:
          break
        seen = (seen + chunk)[-2_000_000:]
        self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk)); self.wfile.flush()
      self.wfile.write(b"0\r\n\r\n")
    finally:
      conn.close()
      if held is not None:
        # a 4xx refusal is not billed; anything else without a usage report keeps its worst case
        self.budget.settle(held, usage_of(seen) or ((0, 0) if 400 <= status < 500 else None))

  def do_POST(self):
    self._go("POST")

  def do_GET(self):
    self._go("GET")


if __name__ == "__main__":
  port, H.up_port = int(sys.argv[1]), int(sys.argv[2])
  H.budget = Budget(os.environ["DJO2_GEMINI_MODEL"], float(os.environ.get("DJO2_BUDGET_USD") or 0),
                    int(os.environ.get("DJO2_MAX_REQUESTS") or 18), float(os.environ.get("DJO2_MIN_GAP_SEC") or 0))
  ThreadingHTTPServer(("0.0.0.0", port), H).serve_forever()
