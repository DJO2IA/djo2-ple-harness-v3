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

  def _gate(self, s, script, written, stub="", left=3600):
    """Runs the loop with a container whose find reports `written` files (list per call)."""
    agent = s.Agent(Session(left)); calls = []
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

  def test_delivery_gate_still_runs_when_verification_no_longer_fits(self):
    s = load(DJO2_VERIFY="0", DJO2_REVIEWS="0")
    script = [reply(s, "I was unable to generate the required files."),
              reply(s, calls=[("write_file", '{"path":"output/submission.zip","content":"x"}')]), reply(s, "done")]
    agent, out, _ = self._gate(s, script, ["", "./output/submission.zip"], left=500)
    self.assertFalse(agent.time_for_verification()); self.assertTrue(agent.time_to_deliver())
    self.assertEqual(out, "done"); self.assertEqual(agent.delivery_nudges, 1); self.assertEqual(script, [])

  def test_delivery_gate_stays_out_of_the_wrap_up_window(self):
    s = load(DJO2_VERIFY="0", DJO2_REVIEWS="0")
    agent, out, _ = self._gate(s, [reply(s, "sorry")], [""], left=100)
    self.assertFalse(agent.time_to_deliver()); self.assertEqual(out, "sorry"); self.assertEqual(agent.delivery_nudges, 0)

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

  def _box(self, s):
    """An agent whose container is a real temporary directory and a real shell."""
    import subprocess, tempfile
    d = os.path.realpath(tempfile.mkdtemp()); s.KEEP_DIR = tempfile.mkdtemp() + "/keep"
    agent = s.Agent(Session(3600)); agent.session.workdir = d; agent.session.limits = {}
    async def ex(cmd, t=120):
      r = subprocess.run(["bash", "-c", cmd], cwd=d, capture_output=True, text=True, timeout=t)
      return {"exit_code": r.returncode, "output": r.stdout + r.stderr}
    agent.session.exec = ex
    def put(name, text):
      os.makedirs(os.path.dirname(os.path.join(d, name)), exist_ok=True)
      with open(os.path.join(d, name), "w") as f: f.write(text)
    def get(name):
      with open(os.path.join(d, name)) as f: return f.read()
    return agent, put, get

  def test_keep_working_restores_a_broken_script(self):
    s = load()
    for broken, rerun in (("def x(:\n", False), ("raise SystemExit(1)\n", True)):  # does not parse / its last run failed
      agent, put, get = self._box(s)
      put("output/solution.py", "print(1)\n")
      asyncio.run(agent.bash("python3 output/solution.py"))
      put("output/solution.py", broken)
      if rerun: asyncio.run(agent.bash("python3 output/solution.py"))
      asyncio.run(agent.keep_working_version())
      self.assertEqual(get("output/solution.py"), "print(1)\n")

  def test_keep_working_never_runs_or_reverts_finished_deliverables(self):
    s = load(); agent, put, get = self._box(s)
    put("make.py", "open('report.txt','w').write('draft')\n")
    asyncio.run(agent.bash("python3 make.py"))
    put("report.txt", "final, edited by hand")            # finished by other means after the generator ran
    asyncio.run(agent.keep_working_version())
    self.assertEqual(get("report.txt"), "final, edited by hand")
    put("make.py", "import sys; sys.exit(3)\n")           # generator now fails: only the script is put back
    asyncio.run(agent.bash("python3 make.py")); asyncio.run(agent.keep_working_version())
    self.assertEqual(get("report.txt"), "final, edited by hand")
    self.assertIn("draft", get("make.py"))

  def test_keep_working_does_not_revert_a_fix_it_cannot_judge(self):
    s = load(); agent, put, get = self._box(s)
    put("a.py", "print(1)\n"); asyncio.run(agent.bash("python3 a.py"))
    put("a.py", "raise SystemExit(1)\n"); asyncio.run(agent.bash("python3 a.py"))
    put("a.py", "print(2)\n"); asyncio.run(agent.bash("python3 a.py 2>&1 | tail -3"))
    asyncio.run(agent.keep_working_version())
    self.assertEqual(get("a.py"), "print(2)\n")

  def test_keep_working_keeps_a_repair_that_was_not_run_again(self):
    s = load(); agent, put, get = self._box(s)
    put("a.py", "print(1)\n"); asyncio.run(agent.bash("python3 a.py"))
    put("a.py", "raise SystemExit(1)\n"); asyncio.run(agent.bash("python3 a.py"))
    put("a.py", "print(2)\n"); asyncio.run(agent.keep_working_version())
    self.assertEqual(get("a.py"), "print(2)\n")
    put("a.py", "print(\n"); asyncio.run(agent.keep_working_version())  # the repair does not parse
    self.assertEqual(get("a.py"), "print(1)\n")

  def test_named_files_are_read_from_the_task_text(self):
    s = load()
    text = ("Write /filesystem/x__blind/output/submission.zip with `calc_book.xlsx`, wire_schedule.csv and design_basis.md. Inputs: docs/spec.pdf. "
            "Name it <project>.docx or *.csv, see https://example.org/a.pdf, mail me@x.json, version 1.2, e.g. Revit. Final: output/model.ifc.")
    self.assertEqual(s.NAMED_FILE.findall(text), ["/filesystem/x__blind/output/submission.zip", "calc_book.xlsx", "wire_schedule.csv", "design_basis.md", "docs/spec.pdf", "output/model.ifc"])

  def test_missing_named_files_looks_everywhere_the_task_points_and_into_archives(self):
    import zipfile
    s = load(); agent, put, get = self._box(s); d = agent.session.workdir
    agent.session.instruction = "Deliver output/submission.zip holding calc.xlsx and note.md; use in/plan.pdf; also report.docx"
    put("in/plan.pdf", "x"); put("output/x", "")
    with zipfile.ZipFile(d + "/output/submission.zip", "w") as z: z.writestr("inner/calc.xlsx", "x")
    self.assertEqual(asyncio.run(agent.missing_named_files()), ["note.md", "report.docx"])
    async def broken(cmd, t=120): return {"exit_code": 127, "output": ""}
    agent.session.exec = broken; self.assertEqual(asyncio.run(agent.missing_named_files()), [])

  def test_missing_named_file_is_asked_for_once(self):
    s = load(DJO2_VERIFY="0", DJO2_REVIEWS="0")
    agent, seen = s.Agent(Session(3600)), []
    script = [reply(s, "done"), reply(s, "done, b.md is only an example")]
    async def connect_mcp(): return "none"
    async def complete(**kw): return script.pop(0)
    async def nothing(): return None
    async def missing(): return ["b.md"]
    agent.connect_mcp, agent.complete, agent.nothing_written, agent.missing_named_files = connect_mcp, complete, nothing, missing
    self.assertEqual(asyncio.run(agent.run()), "done, b.md is only an example")
    self.assertEqual(sum("exists in the work directory" in str(m["content"]) for m in agent.messages), 1)

  def test_reminder_comes_at_half_and_80_percent_only_while_something_is_missing(self):
    s = load(); agent = s.Agent(Session(1)); agent.time_total = 1000; state = {"missing": ["out.zip"]}
    async def missing(): return state["missing"]
    async def nothing(): return None
    agent.missing_named_files, agent.nothing_written = missing, nothing
    async def go():
      return [await agent.reminder(t) for t in (900, 499, 450, 199, 100)]
    out = asyncio.run(go())
    self.assertEqual([bool(x) for x in out], [False, True, False, True, False]); self.assertIn("50 %", out[1]); self.assertIn("out.zip", out[3])
    agent.reminders = [0.5]; state["missing"] = []; self.assertEqual(asyncio.run(agent.reminder(10)), "")

  def test_read_file_returns_the_text_of_documents_and_raw_reads_get_a_hint(self):
    s = load(); agent, put, get = self._box(s); d = agent.session.workdir
    async def rd(path):
      with open(path, "rb") as f: return f.read()
    agent.session.read_file = rd
    try:
      import docx, openpyxl
      w = openpyxl.Workbook(); w.active["A1"] = 2; w.active["B2"] = "=A1*3"; w.save(d + "/c.xlsx")
      x = docx.Document(); x.add_paragraph("Load 30 kN"); t = x.add_table(1, 2); t.cell(0, 0).text = "a"; t.cell(0, 1).text = "b"; x.save(d + "/m.docx")
      self.assertIn("B2: =A1*3", asyncio.run(agent.read_file("c.xlsx")))
      self.assertIn("Load 30 kN\na | b", asyncio.run(agent.read_file("m.docx")))
    except ImportError:
      pass
    put("x.pdf", "%PDF-1.4 broken")
    self.assertIn("binary file", asyncio.run(agent.read_file("x.pdf")))
    put("n.txt", "plain"); self.assertEqual(asyncio.run(agent.read_file("n.txt")), "plain")
    self.assertIn("read_file returns its text", asyncio.run(agent.bash("sed -n '1,20p' x.pdf")))
    for c in ("pdftotext x.pdf - | head", "ls x.pdf", "cat n.txt", "python3 read.py x.pdf"):
      self.assertNotIn("read_file returns its text", asyncio.run(agent.bash(c)), c)

  def test_unopened_inputs_are_listed_once_before_verification(self):
    s = load(DJO2_REVIEWS="0"); agent, put, get = self._box(s); d = agent.session.workdir
    s.DELIVERY_MARK = d + "/.mark"
    for f in ("in/plan A-101.pdf", "in/loads.csv", "in/a.csv", "in/note.txt", "tool.py"): put(f, "x")
    asyncio.run(agent.mark_start()); import time; time.sleep(0.02); put("out/report.md", "x")
    os.utime(d + "/out/report.md", (time.time() + 5,) * 2)
    agent.commands = ['{"path": "in/note.txt"}']
    self.assertEqual(sorted(asyncio.run(agent.unopened_inputs())), ["in/a.csv", "in/loads.csv", "in/plan A-101.pdf"])
    agent.commands.append('{"command": "head -3 in/*.csv"}')
    self.assertEqual(asyncio.run(agent.unopened_inputs()), ["in/plan A-101.pdf"])
    agent.session.instruction = "Write the report."
    async def connect_mcp(): return "none"
    script = [reply(s, "draft"), reply(s, "final")]
    async def complete(**kw): return script.pop(0)
    async def quiet(): return ""
    agent.connect_mcp, agent.complete, agent.inventory, agent.read_drawings, agent.mark_start = connect_mcp, complete, quiet, quiet, quiet
    self.assertEqual(asyncio.run(agent.run()), "final")
    asked = [m["content"] for m in agent.messages if "never opened these: in/plan A-101.pdf" in str(m["content"])]
    self.assertEqual(len(asked), 1); self.assertTrue(asked[0].startswith(s.VERIFY_PROMPT))

  def test_keep_working_command_pattern(self):
    s = load()
    for c in ["python3 output/solution.py output/model.ifc", "cd /app/files/x && python3 make_report.py"]:
      self.assertTrue(s.KEEP_RUN.match(c), c)
    for c in ["ls -R .", "python3 - <<'PY'", "pip install x", "python3 a.py; rm -rf /", "python3 a.py | tee x", "python3 a.py\nrm x"]:
      self.assertFalse(s.KEEP_RUN.match(c), c)

  def test_empty_delivery_is_sent_back_before_verification_and_review(self):
    s = load()
    script = [reply(s, "sorry"), reply(s, calls=[("write_file", '{"path":"r.md","content":"x"}')]),
              reply(s, "draft"), reply(s, "verified"), reply(s, "NO DEFECTS."), reply(s, "NO DEFECTS.")]
    agent, out, _ = self._gate(s, script, [""] + ["./r.md"] * 5)
    asks = [m["content"] for m in agent.messages if m["role"] == "user"][1:]
    self.assertIn("nothing can be graded", asks[0]); self.assertTrue(asks[1].startswith(s.VERIFY_PROMPT))
    self.assertEqual(out, "verified")

  def test_review_verdict_is_read_strictly(self):
    s = load()
    for t in ["NO DEFECTS", "**NO DEFECTS**", "No defects.", "There are no defects."]:
      self.assertTrue(s.NO_DEFECTS.match(t), t)
    for t in ["1. memo.docx says NO DEFECTS but the total is wrong", "No defects in the model, but the schedule is missing", "No defects except row 3"]:
      self.assertFalse(s.NO_DEFECTS.match(t), t)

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
    refused = "this model does not support image input"
    self.assertTrue(asyncio.run(agent.remedy(refused)))                       # first refusal: only the newest picture goes
    self.assertEqual(sum(map(s.has_image, agent.messages)), s.KEEP_IMAGES - 1); self.assertTrue(agent.images_ok)
    async def stream(*a, **k): return reply(s, "ok")
    agent.stream = stream; asyncio.run(agent.complete())                      # accepted again: the count starts over
    self.assertEqual(agent.image_refusals, 0)
    self.assertTrue(asyncio.run(agent.remedy(refused))); self.assertTrue(asyncio.run(agent.remedy(refused)))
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

  def test_pdf_zoom_renders_only_the_region_sharply(self):
    try:
      from PIL import Image, ImageDraw
    except ImportError:
      self.skipTest("Pillow not installed")
    import subprocess, tempfile, shutil
    s = load(DJO2_VISION="1"); d = tempfile.mkdtemp()
    im = Image.new("RGB", (3370, 2384), "white"); ImageDraw.Draw(im).rectangle((2528, 1788, 3370, 2384), fill="red")
    im.save(d + "/a0.pdf", resolution=72)  # A0 sheet, lower right quarter-by-quarter corner red
    blocked = "import sys; sys.modules['fitz'] = None\n"  # forces the pdftoppm path
    ran = 0
    for head in ("", blocked):
      r = subprocess.run([sys.executable, "-c", head + s.VIEW_SCRIPT, d + "/a0.pdf", "1", "0.8,0.8,0.95,0.95", d + "/o"], capture_output=True, text=True)
      if r.returncode == 9: continue
      ran += 1
      self.assertEqual(r.returncode, 0, r.stderr)
      with Image.open(d + "/o") as o:
        self.assertGreater(max(o.size), 1900); self.assertLessEqual(max(o.size), 2000)
        px = o.convert("RGB").getpixel((o.size[0] // 2, o.size[1] // 2))
        self.assertGreater(px[0], 200); self.assertLess(px[1], 60)
    if not ran: self.skipTest("no pdf renderer")

  def test_submission_yaml(self):
    with open(os.path.join(ROOT, "submission.yaml")) as f:
      txt = f.read()
    self.assertIn("model_api: google-cloud/", txt)
    self.assertTrue(os.path.exists(os.path.join(ROOT, "LICENSE")))


class EmptyTurnsAndFinish(unittest.TestCase):
  def agent(self, s, left, script, written):
    agent = s.Agent(Session(left)); efforts = []
    async def connect_mcp(): return "none"
    async def nothing_written(): return None if written() else ""
    async def complete(**kw):
      efforts.append(dict(agent.effort)); return script.pop(0)
    agent.connect_mcp, agent.nothing_written, agent.complete = connect_mcp, nothing_written, complete
    return agent, efforts

  def test_empty_turns_do_not_end_a_long_task_without_a_delivery(self):
    s = load(DJO2_VERIFY="0", DJO2_REVIEWS="0")
    script = [reply(s) for _ in range(4)] + [reply(s, "done")]
    agent, _ = self.agent(s, 6 * 3600, script, lambda: len(script) == 0)
    self.assertEqual(asyncio.run(agent.run()), "done")
    # an endpoint that never says anything still ends the run
    agent, _ = self.agent(s, 6 * 3600, [reply(s) for _ in range(60)], lambda: False)
    self.assertEqual(asyncio.run(agent.run()), "")
    self.assertEqual(agent.delivery_nudges, s.DELIVERY_NUDGES)

  def test_empty_turns_end_quickly_when_time_is_short(self):
    s = load(DJO2_VERIFY="0", DJO2_REVIEWS="0"); script = [reply(s) for _ in range(10)]
    agent, _ = self.agent(s, 300, script, lambda: False)
    asyncio.run(agent.run()); self.assertEqual(len(script), 7)

  def test_last_summary_does_not_spend_its_seconds_on_reasoning(self):
    s = load(); agent, efforts = self.agent(s, 100, [reply(s, "summary")], lambda: True)
    before = dict(agent.effort)
    self.assertEqual(asyncio.run(agent.finish("Time is almost up.")), "summary")
    self.assertEqual(efforts, [{"reasoning_effort": "low"}]); self.assertEqual(agent.effort, before)
    agent, efforts = self.agent(s, 100, [reply(s, "summary")], lambda: True); agent.effort = {}
    asyncio.run(agent.finish("x")); self.assertEqual(efforts, [{}])


if __name__ == "__main__":
  unittest.main(verbosity=2)
