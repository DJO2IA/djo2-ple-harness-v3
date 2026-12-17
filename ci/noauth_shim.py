# Copyright 2026 Ta-Yoshua Lubuimi (DJO² IA). Licensed under the Apache License, Version 2.0.
"""Local pass-through to an anonymous OpenAI-compatible endpoint: drops the Authorization header
(LiteLLM always sends one; OVH AI Endpoints' anonymous access refuses any key) and streams the reply back."""
import http.client, os, random, sys, threading, time, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UP = urllib.parse.urlsplit(sys.argv[2])  # e.g. https://oai.endpoints.kepler.ai.cloud.ovh.net/v1

# OVH documents 2 requests per minute, per IP and per model, for anonymous access. Refused requests come back fast, so
# retrying after a few seconds only keeps the window full (the 6 h stalls of 11.12.2026). Every upstream call, retries
# included, therefore takes the next slot of one shared schedule.
GAP = float(os.environ.get("SHIM_MIN_GAP_SEC", "32"))
MAX_WAIT = float(os.environ.get("SHIM_MAX_WAIT_SEC", "600"))
_lock, _next, _stats = threading.Lock(), 0.0, {"ok": 0, "busy": 0}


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
  with _lock:
    _stats[kind] += 1
    sys.stderr.write(f"upstream calls: {_stats['ok']} answered, {_stats['busy']} refused or failed\n"); sys.stderr.flush()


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
      conn = http.client.HTTPSConnection(UP.hostname, UP.port or 443, timeout=900)
      try:
        conn.request(method, path, body=body, headers=hdrs)
        r = conn.getresponse()
      except OSError:
        r = None
      if r is not None and r.status not in (429, 500, 502, 503, 504):
        count("ok")
        break
      count("busy")
      ra = 0.0
      if r is not None:
        try:
          ra = float(r.getheader("retry-after") or 0)
        except ValueError:
          pass
      push_back((ra if 0 < ra <= 120 else 60) + random.uniform(0, 3))
    if r is None:
      self.send_error(503); return
    self.send_response(r.status)
    for k, v in r.getheaders():
      if k.lower() not in ("transfer-encoding", "connection", "content-length", "content-encoding"):
        self.send_header(k, v)
    self.send_header("transfer-encoding", "chunked")
    self.end_headers()
    while True:
      chunk = r.read1(65536) if hasattr(r, "read1") else r.read(65536)
      if not chunk:
        break
      self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk)); self.wfile.flush()
    self.wfile.write(b"0\r\n\r\n"); conn.close()

  def do_POST(self):
    self._go("POST")

  def do_GET(self):
    self._go("GET")


if __name__ == "__main__":
  ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
