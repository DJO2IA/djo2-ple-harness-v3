# Copyright 2026 Ta-Yoshua Lubuimi (DJO² IA). Licensed under the Apache License, Version 2.0.
"""Front proxy for local dev runs: keeps only the standard OpenAI chat fields in each message before the request
reaches the LiteLLM router. Different gpt-oss-120b hosts add different reasoning fields to their replies
(`reasoning_content`, `channel`, ...); the harness sends them back, and another host may refuse them (400).
Google's evaluation proxy is a single host, so this is only needed for the multi-host local setup."""
import http.client, json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UP_PORT = 4001
KEEP = {"role", "content", "name", "tool_calls", "tool_call_id"}


def clean(body: bytes) -> bytes:
  try:
    req = json.loads(body)
  except ValueError:
    return body
  for m in req.get("messages") or []:
    for k in [k for k in m if k not in KEEP]:
      del m[k]
    for c in m.get("tool_calls") or []:
      for k in [k for k in c if k not in ("id", "type", "function", "index")]:
        del c[k]
      fn = c.get("function") or {}
      for k in [k for k in fn if k not in ("name", "arguments")]:
        del fn[k]
    if m.get("role") == "assistant" and m.get("content") is None and not m.get("tool_calls"):
      m["content"] = ""
  return json.dumps(req).encode()


class H(BaseHTTPRequestHandler):
  protocol_version = "HTTP/1.1"

  def log_message(self, *a):
    pass

  def _go(self, method):
    body = self.rfile.read(int(self.headers.get("content-length") or 0)) if method == "POST" else None
    if body and self.path.rstrip("/").endswith("/chat/completions"):
      body = clean(body)
    hdrs = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "content-length", "connection")}
    conn = http.client.HTTPConnection("127.0.0.1", UP_PORT, timeout=1800)
    try:
      conn.request(method, self.path, body=body, headers=hdrs)
      r = conn.getresponse()
    except OSError:
      self.send_error(502); return
    self.send_response(r.status)
    for k, v in r.getheaders():
      if k.lower() not in ("transfer-encoding", "connection", "content-length"):
        self.send_header(k, v)
    self.send_header("transfer-encoding", "chunked")
    self.end_headers()
    while True:
      chunk = r.read1(65536)
      if not chunk:
        break
      self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk)); self.wfile.flush()
    self.wfile.write(b"0\r\n\r\n"); conn.close()

  def do_POST(self):
    self._go("POST")

  def do_GET(self):
    self._go("GET")


if __name__ == "__main__":
  UP_PORT = int(sys.argv[2])
  ThreadingHTTPServer(("0.0.0.0", int(sys.argv[1])), H).serve_forever()
