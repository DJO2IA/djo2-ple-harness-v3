# Copyright 2026 Ta-Yoshua Lubuimi (DJO² IA). Licensed under the Apache License, Version 2.0.
"""Offline tests of the harness agent loop (real Agent.run, scripted model, stubbed network libraries).

Runs without openai/websockets installed: minimal stubs are injected only if the real packages are missing.
Run: python3 tests/test_agent_loop.py
"""
import asyncio, importlib, os, subprocess, sys, tempfile, types, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _stub_packages():
  try:
    import openai, websockets  # noqa: F401
    return
  except ImportError:
    pass
  o = types.ModuleType("openai")
  class OpenAIError(Exception): pass
  class APIError(OpenAIError): pass
  class APIStatusError(APIError): pass
  class AsyncOpenAI:
    def __init__(self, *a, **k): pass
  for n, v in dict(OpenAIError=OpenAIError, APIError=APIError, APIStatusError=APIStatusError,
                   AsyncOpenAI=AsyncOpenAI).items():
    setattr(o, n, v)
  def __getattr__(name):  # any other openai.X used in except clauses
    cls = type(name, (APIError,), {}); setattr(o, name, cls); return cls
  o.__getattr__ = __getattr__
  sys.modules["openai"] = o
  ws = types.ModuleType("websockets"); wa = types.ModuleType("websockets.asyncio")
  wsrv = types.ModuleType("websockets.asyncio.server"); wex = types.ModuleType("websockets.exceptions")
  wsrv.serve = lambda *a, **k: None
  class ConnectionClosed(Exception): pass
  wex.ConnectionClosed = ConnectionClosed
  sys.modules.update({"websockets": ws, "websockets.asyncio": wa, "websockets.asyncio.server": wsrv,
                      "websockets.exceptions": wex})


_stub_packages()
os.environ.setdefault("MODEL_NAME", "test-model")
os.environ.setdefault("MODEL_BASE_URL", "http://127.0.0.1:9/v1")
os.environ.setdefault("MODEL_API_KEY", "test")


def load(**env):
  for k in ("DJO2_VERIFY", "DJO2_VERIFY_MIN_SEC", "DJO2_REVIEWS", "DJO2_DELIVERY", "DJO2_UNITS"):
    os.environ.pop(k, None)
  os.environ.update(env)
  import serve
  return importlib.reload(serve)


class Session:
  def __init__(self, left):
    self.real = self.home = None  # a real directory for the tests that need a shell
    self.workdir, self.instruction, self.final_message, self._left = "/app", "Write /app/hello.txt", "", left
  def time_left(self):
    return self._left

  async def log(self, text):
    self.logs = getattr(self, "logs", []) + [text]
  async def exec(self, command, timeout_sec=120):
    if self.real is None:
      raise load_error("no shell in this test")
    r = subprocess.run(["bash", "-c", command], cwd=self.real, capture_output=True, text=True, timeout=timeout_sec,
                       env={**os.environ, "HOME": self.home})
    return {"exit_code": r.returncode, "output": r.stdout + r.stderr, "timed_out": False}

  async def write_file(self, path, data, append=False):
    if self.real is None:
      raise load_error("no files in this test")
    with open(path, "w") as f:
      f.write(data)


def load_error(text):
  import taskbridge
  return taskbridge.TaskError(text)


def reply(serve, text="", calls=None):
  r = serve.Reply(); r.text = text; r.finish = "tool_calls" if calls else "stop"
  for i, (name, args) in enumerate(calls or []):
    r.calls[i] = {"id": f"c{i}", "name": name, "arguments": args, "extra": {}, "function_extra": {}}
  return r


def drive(serve, left, script):
  agent = serve.Agent(Session(left)); seen, tools = [], []
  async def connect_mcp(): return "none"
  async def complete(**kw):
    seen.append([m.get("content") for m in agent.messages if m["role"] == "user"])
    return script.pop(0)
  async def run_tool(name, args):
    tools.append(name); return "ok"
  agent.connect_mcp, agent.complete, agent.run_tool = connect_mcp, complete, run_tool
  out = asyncio.run(agent.run())
  return agent, out, seen, tools


class UnitChecker(unittest.TestCase):
  def setUp(self):
    self.m = {}; exec(load().UNITS_SOURCE, self.m)  # the very text the container gets

  def test_known_results(self):
    Q = self.m["Q"]
    for got, want in [((Q(30, "kN/m") * Q(6, "m")**2 / 8).to("kN*m"), 135), ((Q(100, "kN") / (Q(200, "mm") * Q(500, "mm"))).to("MPa"), 1),
                      (Q(1, "ksi").to("MPa"), 6.894757), (Q(1, "kip*ft").to("kN*m"), 1.355818), (Q(150, "pcf").to("kN/m^3"), 23.5631),
                      ((Q(400, "V") * Q(100, "A") * 3**0.5).to("kVA"), 69.28203), (Q(1, "gpm").to("L/s"), 0.0630902), (Q(1, "W/(m^2*K)").to("W m^-2 K^-1"), 1),
                      ((Q(1.2, "kg/m³") * Q(2, "m/s")**2 / 2).to("Pa"), 2.4), (self.m["celsius"](20).to("K"), 293.15), (Q(3.5, "%").to("1"), 0.035),
                      (Q(50, "mm²").to("cm^2"), 0.5), (Q(1, "ton_refrigeration").to("Btu/h"), 12000), ((Q(9, "m^2").sqrt()).to("ft"), 9.84252), (Q(60, "rpm").to("1/s"), 1)]:
      self.assertAlmostEqual(got, want, delta=abs(want) * 2e-5)

  def test_wrong_dimensions_and_units_raise(self):
    Q, E = self.m["Q"], self.m["UnitError"]
    for bad in [lambda: Q(1, "kN") + Q(1, "kN*m"), lambda: Q(1, "MPa").to("kN"), lambda: Q(1, "bar") < Q(1, "m"), lambda: Q(1, "m") + 1, lambda: Q(1, "kNm2x"),
                lambda: Q(1, "degC"), lambda: Q(1, "N/(m"), lambda: Q(1, "m//s"), lambda: float(Q(1, "m")), lambda: Q(1, ""), lambda: Q(1, "m$")]:
      self.assertRaises(E, bad)
    self.assertTrue(Q(1, "bar") > Q(0.9, "atm")); self.assertEqual(Q(1, "mW").to("W"), 1e-3); self.assertEqual(Q(1, "MW").to("W"), 1e6)

  def test_offered_only_where_it_runs(self):
    s = load(DJO2_REVIEWS="0", DJO2_VERIFY="0", DJO2_DELIVERY="0")
    agent, _, _, _ = drive(s, 3600, [reply(s, "done")])
    self.assertNotIn("Unit checker:", agent.messages[0]["content"])
    agent = s.Agent(Session(3600)); agent.session.real = agent.session.home = tempfile.mkdtemp()
    self.assertTrue(asyncio.run(agent.install_units()))


class AgentLoop(unittest.TestCase):
  def test_verification_pass_runs_once_then_answer_accepted(self):
    s = load(DJO2_REVIEWS="0")
    script = [reply(s, calls=[("write_file", '{"path":"/app/hello.txt","content":"HELLO"}')]),
              reply(s, "done (draft)"), reply(s, calls=[("read_file", '{"path":"/app/hello.txt"}')]),
              reply(s, "done (verified)")]
    agent, out, seen, tools = drive(s, 3600, script)
    self.assertEqual(out, "done (verified)")
    self.assertEqual(tools, ["write_file", "read_file"])
    vp = [m for m in agent.messages if m["role"] == "user" and m["content"] == s.VERIFY_PROMPT]
    self.assertEqual(len(vp), 1)
    self.assertEqual(script, [])

  def test_independent_review_rounds(self):
    s = load()
    script = [reply(s, "draft"),                      # author answers
              reply(s, "verified"),                   # after the ledger verification pass
              reply(s, calls=[("read_file", '{"path":"/app/out.csv"}')]),  # reviewer 1 checks
              reply(s, "1. out.csv row 3: wrong total"),                    # reviewer 1 findings
              reply(s, "fixed"),                      # author fixes
              reply(s, "NO DEFECTS"),                 # reviewer 2
              ]
    agent, out, _, tools = drive(s, 6 * 3600, script)
    self.assertEqual(out, "fixed")
    self.assertEqual(agent.reviews, 2)
    self.assertEqual(script, [])
    users = [m["content"] for m in agent.messages if m["role"] == "user"]
    self.assertTrue(any("wrong total" in u for u in users))       # findings reached the author
    self.assertFalse(any(s.REVIEW_PROMPT[:40] in u for u in users))  # reviewer context not kept
    self.assertEqual(tools, ["read_file"])

  def test_no_review_when_time_is_short(self):
    s = load()
    _, out, _, _ = drive(s, 1200, [reply(s, "draft"), reply(s, "verified")])
    self.assertEqual(out, "verified")

  def test_no_verification_when_time_is_short(self):
    s = load()
    agent, out, _, _ = drive(s, 700, [reply(s, "done")])  # 700s < margin(175) + 600
    self.assertEqual(out, "done")
    self.assertFalse(any(m.get("content") == s.VERIFY_PROMPT for m in agent.messages))

  def test_unlimited_time_verifies(self):
    s = load(DJO2_REVIEWS="0")
    _, out, _, _ = drive(s, None, [reply(s, "draft"), reply(s, "final")])
    self.assertEqual(out, "final")

  def test_switch_off(self):
    s = load(DJO2_VERIFY="0", DJO2_REVIEWS="0")
    _, out, _, _ = drive(s, 3600, [reply(s, "done")])
    self.assertEqual(out, "done")

  def test_min_window_configurable(self):
    s = load(DJO2_VERIFY_MIN_SEC="60")
    _, out, _, _ = drive(s, 700, [reply(s, "draft"), reply(s, "final")])
    self.assertEqual(out, "final")

  def test_system_prompt_has_ledger_and_score_guidance(self):
    s = load()
    self.assertIn("/tmp/djo2_ledger.md", s.SYSTEM)
    self.assertIn("/tmp/djo2_ledger.md", s.VERIFY_PROMPT)
    s.SYSTEM.format(workdir="/app", mcp="none", minutes=60)  # placeholders intact

  def test_submission_yaml(self):
    with open(os.path.join(ROOT, "submission.yaml")) as f:
      txt = f.read()
    self.assertIn("model_api: google-cloud/", txt)
    self.assertTrue(os.path.exists(os.path.join(ROOT, "LICENSE")))


class Delivery(unittest.TestCase):
  """The delivery gate against a real shell and real files."""

  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
    self.work, self.home = os.path.join(self.tmp.name, "w"), os.path.join(self.tmp.name, "h")
    os.mkdir(self.work); os.mkdir(self.home)
    with open(os.path.join(self.work, "input.csv"), "w") as f:
      f.write("given")
    os.utime(os.path.join(self.work, "input.csv"), (1, 1))
    self.addCleanup(lambda: os.path.exists("/tmp/.djo2_start") and os.remove("/tmp/.djo2_start"))

  def go(self, s, script, left=3600, writes=None, times=None):
    agent = s.Agent(Session(left)); ses = agent.session; ses.real, ses.home, ses.workdir = self.work, self.home, self.work
    times = list(times or [])
    async def connect_mcp(): return "none"
    async def complete(**kw):
      if times: ses._left = times.pop(0)
      step = script.pop(0)
      if isinstance(step, Exception): raise step
      return step
    async def run_tool(name, args):
      path, text = args["path"], args["content"]
      with open(os.path.join(self.home if path.startswith("~") else self.work, path.lstrip("~")), "w") as f:
        f.write(text)
      return "ok"
    agent.connect_mcp, agent.complete, agent.run_tool = connect_mcp, complete, run_tool
    return agent, asyncio.run(agent.run())

  def w(self, s, path, text="x"):
    import json
    return reply(s, calls=[("write_file", json.dumps({"path": path, "content": text}))])

  def users(self, agent):
    return [m["content"] for m in agent.messages if m["role"] == "user"]

  def test_answer_without_file_is_sent_back(self):
    s = load(DJO2_VERIFY="0", DJO2_REVIEWS="0")
    agent, out = self.go(s, [self.w(s, "~memo.docx"), reply(s, "done"), self.w(s, "memo.md"), reply(s, "now done")])
    self.assertEqual(out, "now done")
    back = [u for u in self.users(agent) if "not accepted yet" in u]
    self.assertEqual(len(back), 1)
    self.assertIn("memo.docx", back[0])  # the stray is named

  def test_gate_ends_after_two_rounds(self):
    s = load(DJO2_VERIFY="0", DJO2_REVIEWS="0")
    script = [reply(s, "answer only")] * 3
    agent, out = self.go(s, script)
    self.assertEqual((out, agent.delivery_nudges, script), ("answer only", 2, []))

  def test_good_file_passes_and_input_does_not_count(self):
    s = load(DJO2_REVIEWS="0")
    agent, out = self.go(s, [self.w(s, "r.json", "{}"), reply(s, "draft"), reply(s, "final")])
    self.assertEqual((out, agent.delivery_nudges), ("final", 0))
    report = [u for u in self.users(agent) if u.startswith(s.VERIFY_PROMPT)][0]
    self.assertIn("r.json", report); self.assertNotIn("input.csv", report)

  def test_damaged_files_are_reported(self):
    s = load(DJO2_VERIFY="0", DJO2_REVIEWS="0")
    agent, out = self.go(s, [self.w(s, "a.docx", "plain text"), self.w(s, "b.pdf", "text"), self.w(s, "c.json", "{"),
                             self.w(s, "d.csv", ""), reply(s, "done"), reply(s, "same"), reply(s, "same")])
    back = [u for u in self.users(agent) if "not accepted yet" in u][0]
    for name in ("a.docx", "b.pdf", "c.json", "d.csv"):
      self.assertIn(name, back)

  def test_warning_when_nothing_is_written_late(self):
    s = load(DJO2_VERIFY="0", DJO2_REVIEWS="0")
    agent, _ = self.go(s, [self.w(s, "~n.txt"), self.w(s, "~n.txt"), self.w(s, "out.md"), reply(s, "ok")],
                       left=10000, times=[9000, 6000, 3900, 3800])
    tools = [m["content"] for m in agent.messages if m["role"] == "tool"]
    self.assertEqual(["harness: no file" in t for t in tools], [False, True, False])

  def test_dead_model_keeps_the_work(self):
    s = load(DJO2_VERIFY="0", DJO2_REVIEWS="0")
    err = lambda: s.openai.OpenAIError("429")
    agent, out = self.go(s, [self.w(s, "out.md"), err(), err()])
    self.assertIn("out.md", out)

  def test_dead_model_from_the_start_is_an_error(self):
    s = load()
    with self.assertRaises(s.openai.OpenAIError):
      self.go(s, [s.openai.OpenAIError("429")])

  def test_switch_off(self):
    s = load(DJO2_VERIFY="0", DJO2_REVIEWS="0", DJO2_DELIVERY="0")
    _, out = self.go(s, [reply(s, "answer")])
    self.assertEqual(out, "answer")


class TimeCap(unittest.TestCase):
  def left(self, cap, limit):
    import taskbridge
    os.environ["DJO2_TIME_CAP_SEC"] = cap
    self.addCleanup(os.environ.pop, "DJO2_TIME_CAP_SEC", None)
    left = taskbridge.Session(None, {"instruction": "", "limits": {"agent_timeout_sec": limit}}).time_left()
    return None if left is None else round(left)

  def test_cap(self):
    self.assertEqual(self.left("100", 500), 100)
    self.assertEqual(self.left("500", 100), 100)
    self.assertEqual(self.left("", 500), 500)
    self.assertEqual(self.left("100", None), 100)


if __name__ == "__main__":
  unittest.main(verbosity=2)
