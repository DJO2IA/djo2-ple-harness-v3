# Copyright 2026 Ta-Yoshua Lubuimi (DJO² IA). Licensed under the Apache License, Version 2.0.
"""Local pass-through to an anonymous OpenAI-compatible endpoint: drops the Authorization header
(LiteLLM always sends one; OVH AI Endpoints' anonymous access refuses any key) and streams the reply back."""
import http.client, sys, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UP = urllib.parse.urlsplit(sys.argv[2])  # e.g. https://oai.endpoints.kepler.ai.cloud.ovh.net/v1


class H(BaseHTTPRequestHandler):
  protocol_version = "HTTP/1.1"

  def log_message(self, *a):
    pass

  def _go(self, method):
    body = self.rfile.read(int(self.headers.get("content-length") or 0)) if method == "POST" else None
    path = UP.path.rstrip("/") + self.path.removeprefix("/v1")
    conn = http.client.HTTPSConnection(UP.hostname, UP.port or 443, timeout=900)
    hdrs = {"content-type": self.headers.get("content-type", "application/json"), "accept": "*/*"}
    conn.request(method, path, body=body, headers=hdrs)
    r = conn.getresponse()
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
