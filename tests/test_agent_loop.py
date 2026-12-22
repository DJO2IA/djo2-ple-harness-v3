# Copyright 2026 Ta-Yoshua Lubuimi (DJO² IA). Licensed under the Apache License, Version 2.0.
"""Offline tests of the harness agent loop (real Agent.run, scripted model, stubbed network libraries).

Runs without openai/websockets installed: minimal stubs are injected only if the real packages are missing.
Run: python3 tests/test_agent_loop.py
"""
import asyncio, importlib, os, sys, types, unittest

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
  for k in ("DJO2_VERIFY", "DJO2_VERIFY_MIN_SEC", "DJO2_REVIEWS"):
    os.environ.pop(k, None)
  os.environ.update(env)
  import serve
  return importlib.reload(serve)


class Session:
  def __init__(self, left):
    self.workdir, self.instruction, self.final_message, self._left = "/app", "Write /app/hello.txt", "", left
  def time_left(self):
    return self._left

  async def log(self, text):
    pass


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

  def _gate(self, s, script, written, stub=""):
    """Runs the loop with a container whose find reports `written` files (list per call)."""
    agent = s.Agent(Session(3600)); calls = []
    async def ex(cmd, t=120):
      calls.append(cmd)
      if cmd.startswith("touch"): return {"exit_code": 0, "output": ""}
      if "find_spec" in cmd: return {"exit_code": 0, "output": "python3 tesseract \nnumpy PIL ifcopenshell\n"}
      if "djo2_drawings" in cmd: return {"exit_code": 0, "output": "images=7 chars=5120\n"}
      if "find ." in cmd: return {"exit_code": 0, "output": written.pop(0) if written else ""}
      if "grep" in cmd: return {"exit_code": 0, "output": stub}
      return {"exit_code": 0, "output": ""}
    agent.session.exec = ex
    async def connect_mcp(): return "none"
    async def complete(**kw): return script.pop(0)
    async def run_tool(name, args): return "ok"
    agent.connect_mcp, agent.complete, agent.run_tool = connect_mcp, complete, run_tool
    return agent, asyncio.run(agent.run()), calls

  def test_delivery_gate_sends_back_an_answer_without_files(self):
    s = load(DJO2_VERIFY="0", DJO2_REVIEWS="0")
    script = [reply(s, "I'm sorry, but I'm not able to provide it."),
              reply(s, calls=[("write_file", '{"path":"output/solution.py","content":"x"}')]), reply(s, "done")]
    agent, out, calls = self._gate(s, script, ["", "./output/solution.py"], stub="./output/solution.py")
    self.assertEqual(out, "done"); self.assertEqual(agent.delivery_nudges, 1); self.assertEqual(script, [])
    sent = [m["content"] for m in agent.messages if m["role"] == "user" and "nothing can be graded" in m["content"]]
    self.assertEqual(len(sent), 1); self.assertIn("./output/solution.py is still the stub", sent[0])
    self.assertTrue(calls[0].startswith("touch /tmp/.djo2_start"))

  def test_delivery_gate_is_bounded_and_silent_when_files_exist(self):
    s = load(DJO2_VERIFY="0", DJO2_REVIEWS="0")
    agent, out, _ = self._gate(s, [reply(s, "a"), reply(s, "b"), reply(s, "c")], ["", "", ""])
    self.assertEqual(out, "c"); self.assertEqual(agent.delivery_nudges, 2)
    agent, out, _ = self._gate(s, [reply(s, "done")], ["./report.md"])
    self.assertEqual(out, "done"); self.assertEqual(agent.delivery_nudges, 0)

  def test_container_inventory_reaches_the_task_message(self):
    s = load(DJO2_VERIFY="0", DJO2_REVIEWS="0")
    agent, out, _ = self._gate(s, [reply(s, "done")], ["./x.md"])
    task = [m["content"] for m in agent.messages if m["role"] == "user"][0]
    self.assertIn("Container tools (measured at start): python3 tesseract numpy PIL ifcopenshell", task)
    self.assertIn("You cannot see images", s.SYSTEM)

  def test_drawings_are_read_once_and_announced(self):
    s = load(DJO2_VERIFY="0", DJO2_REVIEWS="0")
    agent, out, calls = self._gate(s, [reply(s, "done")], ["./x.md"])
    task = [m["content"] for m in agent.messages if m["role"] == "user"][0]
    self.assertIn("read the text on 7 input image(s) with OCR into /tmp/djo2_drawings.txt", task)
    self.assertEqual(sum("djo2_drawings" in c for c in calls), 1)
    self.assertIn("command -v tesseract", s.OCR_SCRIPT)

  def test_keep_working_restores_a_script_that_broke_after_working(self):
    s = load(DJO2_VERIFY="0", DJO2_REVIEWS="0")
    agent = s.Agent(Session(3600)); calls = []; runs = iter([0, 1, 1, 0])  # works, later fails, still fails at the end, works after restore
    async def ex(cmd, t=120):
      calls.append(cmd)
      if cmd.startswith("python3 output/solution.py"): return {"exit_code": next(runs), "output": ""}
      if "cp -a /tmp/djo2_last_good" in cmd: return {"exit_code": 0, "output": "restored\n"}
      return {"exit_code": 0, "output": "./x\n" if "find . -xdev" in cmd and "-print " in cmd else ""}
    agent.session.exec = ex; agent.session.limits = {}
    async def go():
      r = await agent.bash("python3 output/solution.py", 60)
      self.assertEqual(agent.good_run, "python3 output/solution.py")
      await agent.bash("python3 output/solution.py", 60)   # second run of the loop: exit 1, no new snapshot
      await agent.keep_working_version()
    asyncio.run(go())
    self.assertTrue(any("cp -a /tmp/djo2_last_good/. ." in c for c in calls))
    self.assertEqual(sum("cp --parents" in c for c in calls), 1, "only the good run was snapshotted")

  def test_keep_working_ignores_other_commands_and_leaves_working_files(self):
    s = load()
    self.assertTrue(s.KEEP_RUN.match("python3 output/solution.py output/model.ifc"))
    self.assertTrue(s.KEEP_RUN.match("cd /app/files/x && python3 make_report.py"))
    for c in ["ls -R .", "python3 - <<'PY'", "pip install x", "python3 a.py; rm -rf /", "python3 a.py | tee x"]:
      self.assertFalse(s.KEEP_RUN.match(c), c)
    agent = s.Agent(Session(3600)); calls = []
    async def ex(cmd, t=120):
      calls.append(cmd); return {"exit_code": 0, "output": ""}
    agent.session.exec = ex; agent.good_run = "python3 output/solution.py"
    asyncio.run(agent.keep_working_version())
    self.assertFalse(any("cp -a" in c for c in calls), "nothing restored while the final version works")

  def test_delivery_gate_never_blocks_on_its_own_failure(self):
    s = load(DJO2_VERIFY="0", DJO2_REVIEWS="0")
    _, out, _, _ = drive(s, 3600, [reply(s, "done")])   # Session without exec: gate off
    self.assertEqual(out, "done")

  def test_submission_yaml(self):
    with open(os.path.join(ROOT, "submission.yaml")) as f:
      txt = f.read()
    self.assertIn("model_api: google-cloud/", txt)
    self.assertTrue(os.path.exists(os.path.join(ROOT, "LICENSE")))


if __name__ == "__main__":
  unittest.main(verbosity=2)
