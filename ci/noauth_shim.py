# Copyright 2026 Ta-Yoshua Lubuimi (DJO² IA). Licensed under the Apache License, Version 2.0.
"""Local pass-through to an anonymous OpenAI-compatible endpoint: drops the Authorization header
(LiteLLM always sends one; OVH AI Endpoints' anonymous access refuses any key) and streams the reply back."""
import http.client, random, sys, time, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UP = urllib.parse.urlsplit(sys.argv[2])  # e.g. https://oai.endpoints.kepler.ai.cloud.ovh.net/v1


class H(BaseHTTPRequestHandler):
  protocol_version = "HTTP/1.1"

  def log_message(self, *a):
    pass

  def _go(self, method):
    body = self.rfile.read(int(self.headers.get("content-length") or 0)) if method == "POST" else None
    path = UP.path.rstrip("/") + self.path.removeprefix("/v1")
    hdrs = {"content-type": self.headers.get("content-type", "application/json"), "accept": "*/*"}
    # anonymous access is rate limited: wait briefly and retry 429/5xx here (up to ~2 min), then hand the error
    # back so the router can try another host and the harness can retry, instead of one call hanging for long
    deadline, wait = time.time() + 120, 5.0
    while True:
      conn = http.client.HTTPSConnection(UP.hostname, UP.port or 443, timeout=900)
      try:
        conn.request(method, path, body=body, headers=hdrs)
        r = conn.getresponse()
      except OSError:
        r = None
      if r is not None and r.status not in (429, 500, 502, 503, 504):
        break
      if time.time() + wait > deadline:
        if r is None:
          self.send_error(502); return
        break
      if r is not None:
        try:
          ra = float(r.getheader("retry-after") or 0)
        except ValueError:
          ra = 0
        r.read(); conn.close()
        wait = min(max(wait, ra if 0 < ra <= 60 else wait), 60)
      sys.stderr.write(f"upstream busy ({r.status if r else 'error'}), retry in {wait:.0f}s\n")
      time.sleep(wait + random.uniform(0, 3)); wait = min(wait * 1.6, 60)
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
