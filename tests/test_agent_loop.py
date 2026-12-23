# Copyright 2026 Ta-Yoshua Lubuimi (DJO² IA). Licensed under the Apache License, Version 2.0.
"""Offline tests of the harness agent loop (real Agent.run, scripted model, stubbed network libraries).

Runs without openai/websockets installed: minimal stubs are injected only if the real packages are missing.
Run: python3 tests/test_agent_loop.py
"""
import asyncio, importlib, json, os, sys, types, unittest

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
  for k in ("DJO2_VERIFY", "DJO2_VERIFY_MIN_SEC", "DJO2_REVIEWS", "DJO2_VISION"):
    os.environ.pop(k, None)
  os.environ.update(env)
  import harness
  return importlib.reload(harness)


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
    s.SYSTEM.format(workdir="/app", mcp="none", minutes=60, images="")  # placeholders intact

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
    self.assertIn("You cannot see images", agent.messages[0]["content"])  # text-only model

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

  # --- images (view_image) ---
  def _viewer(self, s, png=b"\x89PNG" + b"x" * 50, code=0):
    agent = s.Agent(Session(3600)); cmds = []
    async def ex(cmd, t=120):
      cmds.append(cmd); return {"exit_code": code, "output": "page 4000x3000 px, region 2000x1500 px, shown at 2000x1500 px\n"}
    async def rd(path):
      return png
    agent.session.exec, agent.session.read_file, agent.session.limits = ex, rd, {}
    return agent, cmds

  def test_view_image_reaches_the_model_as_an_image_part(self):
    s = load(DJO2_VISION="1")
    self.assertIn("view_image", [t["function"]["name"] for t in s.TOOLS])
    agent, cmds = self._viewer(s)
    async def go():
      out = await agent.run_tool("view_image", {"path": "in/A 101.png", "crop": [0.5, 0, 1, 0.5]})
      agent.messages = [{"role": "system", "content": "s"}, {"role": "tool", "tool_call_id": "c", "content": out}]
      agent.send_images()
    asyncio.run(go())
    self.assertIn("'/app/in/A 101.png'", cmds[0])  # quoted
    m = agent.messages[-1]
    self.assertTrue(s.has_image(m)); self.assertEqual(m["role"], "user")
    self.assertTrue(m["content"][1]["image_url"]["url"].startswith("data:image/png;base64,"))
    self.assertEqual(agent.new_images, [])
    self.assertLess(agent.estimate_prompt_tokens(), 3000)  # base64 is not counted as text

  def test_view_image_rejects_bad_input_and_text_only_models_do_not_get_it(self):
    s = load(DJO2_VISION="1")
    agent, _ = self._viewer(s)
    self.assertIn("crop must be", asyncio.run(agent.run_tool("view_image", {"path": "a.png", "crop": [0.9, 0, 0.1, 1]})))
    agent, _ = self._viewer(s, png=b"plain text", code=1)
    self.assertIn("cannot show", asyncio.run(agent.run_tool("view_image", {"path": "a.txt"})))
    self.assertEqual(agent.new_images, [])
    s = load()  # test-model: text only
    self.assertNotIn("view_image", [t["function"]["name"] for t in s.TOOLS])
    self.assertIn("cannot see images", s.IMAGES_TEXT_ONLY)

  def test_images_are_dropped_when_refused_and_when_compacting(self):
    s = load(DJO2_VISION="1")
    agent, _ = self._viewer(s)
    pic = lambda: {"role": "user", "content": [{"type": "text", "text": "Image"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]}
    agent.messages = [{"role": "system", "content": "s"}] + [pic() for _ in range(12)]
    asyncio.run(agent.compact())
    self.assertEqual(sum(map(s.has_image, agent.messages)), s.KEEP_IMAGES)
    self.assertFalse(agent.drop_images("max_tokens is too large"))
    self.assertTrue(asyncio.run(agent.remedy("this model does not support image input")))
    self.assertEqual(sum(map(s.has_image, agent.messages)), 0)
    self.assertIn("takes no images", asyncio.run(agent.view_image("a.png")))

  def test_view_script_renders_and_crops(self):
    try:
      from PIL import Image
    except ImportError:
      self.skipTest("Pillow not installed")
    import subprocess, tempfile
    s = load(DJO2_VISION="1"); d = tempfile.mkdtemp()
    Image.new("RGB", (6000, 4000), "white").save(d + "/a.png")
    Image.new("RGB", (800, 600), "white").save(d + "/a.pdf")
    for src, box, size in (("a.png", "0,0,1,1", (2000, 1333)), ("a.png", "0.5,0.5,0.75,0.75", (1500, 1000)), ("a.pdf", "0,0,1,1", None)):
      r = subprocess.run([sys.executable, "-c", s.VIEW_SCRIPT, f"{d}/{src}", "1", box, d + "/o"], capture_output=True, text=True)
      if src.endswith("pdf") and r.returncode == 9:
        continue
      self.assertEqual(r.returncode, 0, r.stderr)
      if size:
        self.assertEqual(Image.open(d + "/o").size, size)

  def test_engineering_check_tool_is_exposed_and_fails_closed(self):
    s = load()
    self.assertIn("engineering_check", [t["function"]["name"] for t in s.TOOLS])
    agent = s.Agent(Session(3600))
    good = asyncio.run(agent.run_tool("engineering_check", {"payload": {
        "quantities": [{"name": "load", "value": 2.5, "unit": "kN", "to_unit": "N"}],
        "checks": [{"kind": "deflection_span", "name": "beam", "deflection": 10,
                    "deflection_unit": "mm", "span": 6, "span_unit": "m", "limit_ratio": 250}],
    }}))
    result = json.loads(good)
    self.assertTrue(result["ok"])
    self.assertEqual(result["quantities"][0]["converted_value"], 2500)
    bad = asyncio.run(agent.run_tool("engineering_check", {"payload": {
        "quantities": [{"name": "bad", "value": 1, "unit": "kN", "to_unit": "m"}],
    }}))
    result = json.loads(bad)
    self.assertFalse(result["ok"])
    self.assertIn("dimension mismatch", result["errors"][0]["error"])

  def test_submission_yaml(self):
    with open(os.path.join(ROOT, "submission.yaml")) as f:
      txt = f.read()
    self.assertIn("model_api: google-cloud/", txt)
    self.assertTrue(os.path.exists(os.path.join(ROOT, "LICENSE")))


if __name__ == "__main__":
  unittest.main(verbosity=2)
