# Copyright 2026 Ta-Yoshua Lubuimi (DJO² IA). Licensed under the Apache License, Version 2.0.
"""Offline tests of the local dev setup: python3 tests/test_local_model.py"""
import http.client, json, os, subprocess, sys, tempfile, threading, unittest
from http.server import ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ci"))
import judge_server as J, pick_gguf as P

FAKE = """import sys, json
from http.server import BaseHTTPRequestHandler, HTTPServer
class H(BaseHTTPRequestHandler):
  def log_message(self, *a): pass
  def do_GET(self): self.send_response(200); self.end_headers()
  def do_POST(self):
    self.rfile.read(int(self.headers['content-length'])); d = json.dumps({'path': self.path}).encode()
    self.send_response(200); self.send_header('content-length', str(len(d))); self.end_headers(); self.wfile.write(d)
HTTPServer(('127.0.0.1', int(sys.argv[1])), H).serve_forever()"""


class LocalModel(unittest.TestCase):
  def test_weights(self):
    files = ["gemma-4-E4B-it-f16.gguf", "gemma-4-E4B-it-Q8_0.gguf", "gemma-4-E4B-it-Q4_K_M.gguf", "mmproj-gemma-4-E4B-it-f16.gguf", "mmproj-gemma-4-E4B-it-Q8_0.gguf", "README.md"]
    self.assertEqual(P.choose(files, True), ("gemma-4-E4B-it-Q4_K_M.gguf", "mmproj-gemma-4-E4B-it-Q8_0.gguf"))
    self.assertEqual(P.choose(["eagle3-gpt-oss-20b-BF16.gguf", "gpt-oss-20b-MXFP4.gguf"], False), ("gpt-oss-20b-MXFP4.gguf", None))
    self.assertEqual(P.choose(["a-Q8_0.gguf"], True), ("a-Q8_0.gguf", None))

  def test_judge_starts_on_demand_and_frees_the_agent_first(self):
    d = tempfile.mkdtemp(); J.UP_PORT = 18098
    agent = subprocess.Popen(["sleep", "60"]); threading.Thread(target=agent.wait, daemon=True).start()
    with open(d + "/pid", "w") as f: f.write(str(agent.pid))
    J.H.judge = J.Judge(d + "/pid", [sys.executable, "-c", FAKE, "18098"])
    s = ThreadingHTTPServer(("127.0.0.1", 0), J.H); threading.Thread(target=s.serve_forever, daemon=True).start()
    self.assertIsNone(J.H.judge.proc); self.assertIsNone(agent.poll())
    try:
      for _ in range(2):
        c = http.client.HTTPConnection("127.0.0.1", s.server_port); c.request("POST", "/v1/chat/completions", b"{}"); r = c.getresponse()
        self.assertEqual((r.status, json.loads(r.read())["path"]), (200, "/v1/chat/completions")); c.close()
      self.assertIsNotNone(agent.poll())
    finally:
      J.H.judge.proc.kill(); J.H.judge.proc.wait(); s.shutdown(); s.server_close()

  def test_proxy_names_the_real_model_and_routes_the_judge(self):
    out = tempfile.mkdtemp() + "/c.json"
    subprocess.run([sys.executable, os.path.join(ROOT, "ci/proxy_config.py"), out], check=True, capture_output=True, env={**os.environ, "DJO2_LOCAL_MODEL": "gpt-oss-20b"})
    m = {x["model_name"]: x["litellm_params"] for x in json.load(open(out))["model_list"]}
    self.assertEqual(set(m), {"gpt-oss-20b", "gpt-oss-20b-judge", "claude-opus-5-5-judge"})
    self.assertIn(":4100", m["gpt-oss-20b"]["api_base"]); self.assertIn(":4200", m["claude-opus-5-5-judge"]["api_base"])


if __name__ == "__main__":
  unittest.main()
