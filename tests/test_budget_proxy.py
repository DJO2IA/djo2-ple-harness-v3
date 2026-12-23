# Copyright 2026 Ta-Yoshua Lubuimi (DJO² IA). Licensed under the Apache License, Version 2.0.
"""Offline tests of the dev budget: python3 tests/test_budget_proxy.py"""
import http.client, json, os, sys, tempfile, threading, unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ci"))
import budget_proxy as B


def body(out=1000, pad=0):
  return json.dumps({"model": "m", "messages": [{"role": "user", "content": "x" * pad}], "max_completion_tokens": out}).encode()


class BudgetTest(unittest.TestCase):
  def setUp(self):
    self.dead = tempfile.mkdtemp() + "/dead"

  def make(self, model="gemini-4-neon", usd=1.0, n=100):
    b = B.Budget(model, usd, n, dead_file=self.dead); b.say = lambda t: None; return b

  def test_paid_model_needs_a_budget_and_unknown_model_a_price(self):
    for args in (("gemini-4-neon", 0, 5), ("gemini-9", 5, 5), ("gemini-4-hydrogen", 0, 0)):
      with self.assertRaises(SystemExit):
        self.make(*args)
    self.make("gemini-4-hydrogen", 0, 18)

  def test_a_call_that_could_pass_the_budget_is_never_sent(self):
    b = self.make(usd=1.0)
    self.assertIsNone(b.admit(body(out=70000)))            # 70k output = 1.05 USD
    self.assertTrue(os.path.exists(self.dead))

  def test_parallel_calls_share_the_budget(self):
    b = self.make(usd=1.0)
    self.assertIsNotNone(b.admit(body(out=40000))); self.assertIsNone(b.admit(body(out=40000)))  # 0.60 held + 0.60

  def test_usage_replaces_the_worst_case_and_missing_usage_keeps_it(self):
    b = self.make(usd=1.0)
    _, held = b.admit(body(out=60000)); b.settle(held, (1000, 1000)); self.assertAlmostEqual(b.spent, 0.018)
    _, held = b.admit(body(out=60000)); b.settle(held, None); self.assertGreater(b.spent, 0.9); self.assertAlmostEqual(b.held, 0)

  def test_request_limit(self):
    b = self.make("gemini-4-hydrogen", 0, 2)
    self.assertEqual([b.admit(body()) is not None for _ in range(3)], [True, True, False])

  def test_usage_from_stream_and_json_counts_hidden_reasoning(self):
    sse = b'data: {"choices":[{}]}\n\ndata: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":40}}\n\ndata: [DONE]\n\n'
    self.assertEqual(B.usage_of(sse), (10, 30))
    self.assertEqual(B.usage_of(b'{"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}}'), (7, 3))
    self.assertIsNone(B.usage_of(b'{"error":{}}'))

  def test_passes_messages_unchanged_and_answers_402_when_used_up(self):
    got = []
    class Up(BaseHTTPRequestHandler):
      def log_message(self, *a): pass
      def do_POST(self):
        got.append(self.rfile.read(int(self.headers["content-length"])))
        out = b'{"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}'
        self.send_response(200); self.send_header("content-length", str(len(out))); self.end_headers(); self.wfile.write(out)
    up = ThreadingHTTPServer(("127.0.0.1", 0), Up); threading.Thread(target=up.serve_forever, daemon=True).start()
    B.H.budget, B.H.up_port = self.make("gemini-4-hydrogen", 0, 1), up.server_port
    px = ThreadingHTTPServer(("127.0.0.1", 0), B.H); threading.Thread(target=px.serve_forever, daemon=True).start()
    sent = json.dumps({"messages": [{"role": "assistant", "tool_calls": [{"id": "a", "extra_content": {"google": {"thought_signature": "S"}}}]}]}).encode()
    codes = []
    for _ in range(2):
      c = http.client.HTTPConnection("127.0.0.1", px.server_port); c.request("POST", "/v1/chat/completions", sent); r = c.getresponse(); r.read(); codes.append(r.status); c.close()
    self.assertEqual(codes, [200, 402]); self.assertEqual(got, [sent])
    px.shutdown(); up.shutdown(); px.server_close(); up.server_close()

  def test_pictures_are_held_as_picture_tokens_not_as_base64_text(self):
    b = self.make("gemini-4-neon", 20.0, 10)
    def body(n, text=""):
      part = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 1_000_000}}
      return json.dumps({"max_completion_tokens": 64000, "messages": [{"role": "user", "content": [part] * n + [{"type": "text", "text": text}]}]}).encode()
    held = b.admit(body(8))[1]
    self.assertLess(held, 1.2); self.assertGreaterEqual(held, b.cost(8 * B.IMAGE_TOKENS, 64000))
    self.assertGreater(b.admit(body(0, "x" * 3_000_000))[1], 3.0)  # long text is still charged in full


if __name__ == "__main__":
  unittest.main()
