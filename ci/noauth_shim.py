# Copyright 2026 Ta-Yoshua Lubuimi (DJO² IA). Licensed under the Apache License, Version 2.0.
"""Local pass-through to an anonymous OpenAI-compatible endpoint: drops the Authorization header
(LiteLLM always sends one; OVH AI Endpoints' anonymous access refuses any key) and streams the reply back."""
import http.client, os, random, sys, threading, time, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UP = urllib.parse.urlsplit(sys.argv[2]) if __name__ == "__main__" else None  # e.g. https://oai.endpoints.kepler.ai.cloud.ovh.net/v1

# OVH documents 2 requests per minute, per IP and per model, for anonymous access. Refused requests come back fast, so
# retrying after a few seconds only keeps the window full (the 6 h stalls of 11.12.2026). Every upstream call, retries
# included, therefore takes the next slot of one shared schedule.
GAP = float(os.environ.get("SHIM_MIN_GAP_SEC", "32"))
MAX_WAIT = float(os.environ.get("SHIM_MAX_WAIT_SEC", "600"))
TIMEOUT = float(os.environ.get("SHIM_TIMEOUT_SEC", "900"))
# Without a single answer for this long, /tmp/shim.dead is written and the CI job stops the run (invalid, not a zero)
# instead of holding a runner for 6 h (run 50110754596: 369 refusals in a row).
DEAD_AFTER = float(os.environ.get("SHIM_DEAD_AFTER_SEC", "5400"))
DEAD_FILE = os.environ.get("SHIM_DEAD_FILE", "/tmp/shim.dead")
_lock, _next, _stats = threading.Lock(), 0.0, {"ok": 0, "busy": 0}
_streak = {"n": 0, "since": 0.0}  # refusals in a row and the time of the first one


def take_slot(deadline):
  """Waits for the next free slot; False (and no slot used) if it lies beyond the deadline."""
  global _next
  with _lock:
    at = max(time.time(), _next)
    if at > deadline:
      return False
    _next = at + GAP
  time.sleep(max(0.0, at - time.time()))
  return True


def push_back(sec):
  """After a refusal: nobody calls again for `sec` seconds."""
  global _next
  with _lock:
    _next = max(_next, time.time() + sec)


def count(kind):
  """Counts one upstream call; returns the number of refusals in a row."""
  with _lock:
    _stats[kind] += 1
    if kind == "ok":
      _streak["n"] = 0
    else:
      if not _streak["n"]:
        _streak["since"] = time.time()
      _streak["n"] += 1
      if time.time() - _streak["since"] > DEAD_AFTER and not os.path.exists(DEAD_FILE):
        with open(DEAD_FILE, "w") as f:
          f.write(f"no answer for {DEAD_AFTER:.0f} s, {_streak['n']} refusals in a row\n")
    sys.stderr.write(f"upstream calls: {_stats['ok']} answered, {_stats['busy']} refused or failed\n"); sys.stderr.flush()
    return _streak["n"]


def describe(r, body):
  """Why a call was refused: status, request size, limit headers and the start of the error text. No request content."""
  size = f"request {len(body or b'')} bytes"
  if r is None:
    return f"refused: connection failed, {size}"
  limits = {k.lower(): v for k, v in r.getheaders() if "ratelimit" in k.lower().replace("-", "") or k.lower() == "retry-after"}
  return f"refused: HTTP {r.status}, {size}, {limits}, {r.peek(200)[:200]!r}"


def pause(streak):
  """Seconds without calls after the n-th refusal in a row: 60, 60, 60, 120, 240, 480, then 600."""
  return min(600.0, 60.0 * 2 ** max(0, streak - 3))


def answered(method, path, status, size, complete):
  return method == "POST" and path.rstrip("/").endswith("completions") and 200 <= status < 300 and size > 0 and complete


class H(BaseHTTPRequestHandler):
  protocol_version = "HTTP/1.1"

  def log_message(self, *a):
    pass

  def _go(self, method):
    body = self.rfile.read(int(self.headers.get("content-length") or 0)) if method == "POST" else None
    path = UP.path.rstrip("/") + self.path.removeprefix("/v1")
    hdrs = {"content-type": self.headers.get("content-type", "application/json"), "accept": "*/*"}
    deadline = time.time() + MAX_WAIT
    r = conn = None
    while take_slot(deadline):
      if conn is not None:
        conn.close()
      # https for a provider; plain http only for a model served on this runner itself (llama.cpp, see dev-artifacts.yml)
      conn = (http.client.HTTPConnection(UP.hostname, UP.port or 80, timeout=TIMEOUT) if UP.scheme == "http" and UP.hostname in ("127.0.0.1", "localhost")
              else http.client.HTTPSConnection(UP.hostname, UP.port or 443, timeout=TIMEOUT))
      try:
        conn.request(method, path, body=body, headers=hdrs)
        r = conn.getresponse()
      except OSError:
        r = None
      if r is not None and r.status not in (429, 500, 502, 503, 504):
        break  # terminal: counted after the reply, and only a complete answer counts as answered
      sys.stderr.write(describe(r, body) + "\n")
      streak = count("busy")
      ra = 0.0
      if r is not None:
        try:
          ra = float(r.getheader("retry-after") or 0)
        except ValueError:
          pass
      push_back(max(ra if 0 < ra <= 3600 else 0, pause(streak)) + random.uniform(0, 3))
    if r is None:
      count("busy")
      self.send_error(503); return
    self.send_response(r.status)
    for k, v in r.getheaders():
      if k.lower() not in ("transfer-encoding", "connection", "content-length", "content-encoding"):
        self.send_header(k, v)
    self.send_header("transfer-encoding", "chunked")
    self.end_headers()
    size, complete = 0, False
    try:
      while True:
        chunk = r.read1(65536) if hasattr(r, "read1") else r.read(65536)
        if not chunk:
          complete = True
          break
        size += len(chunk)
        self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk)); self.wfile.flush()
      self.wfile.write(b"0\r\n\r\n")
    finally:
      conn.close()
      # only a finished, non-empty 2xx reply to a completion request is an answer (400/401/402/404, GET, cut-off: not)
      count("ok" if answered(method, self.path, r.status, size, complete) else "busy")

  def do_POST(self):
    self._go("POST")

  def do_GET(self):
    self._go("GET")


if __name__ == "__main__":
  ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
