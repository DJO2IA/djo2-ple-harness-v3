# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tool-calling harness for any OpenAI-compatible model endpoint.

Connects to `MODEL_BASE_URL` using `MODEL_API_KEY` and `MODEL_NAME`. The model
works in the task container through four built-in tools (`bash`, `read_file`,
`write_file`, `edit_file`) plus the task's own MCP tools, and finishes when it
provides a complete answer without calling a tool. That answer becomes the final
message. Calls go to the Chat Completions API, or to the Responses API for
OpenAI's GPT-6 models (`RESPONSES_MODELS`).

Optional environment variables: `MAX_OUTPUT_TOKENS` (default `32000`),
`COMPACT_AT_TOKENS` (default `150000`), and `REASONING_EFFORT` (default `max`
for Claude, GLM, GPT-6 and DeepSeek-V4, `high` for other models).
"""

from __future__ import annotations

import asyncio
import json
import os
import posixpath
import re
import sys
import types
from typing import Any

import openai
import taskbridge

MODEL = os.environ.get("MODEL_NAME", "")
# The model's highest reasoning level: max for Claude, GLM, GPT-6 and
# DeepSeek-V4, high for the others (Gemini refuses max). REASONING_EFFORT
# overrides it.
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)
# OpenAI's GPT-6 models only support function tools combined with
# reasoning_effort on the Responses API. Other models also switch to
# /v1/responses if /v1/chat/completions returns a 400 directing them there.
RESPONSES_MODELS = ("gpt-6",)
RESPONSES_ONLY = re.compile(
    r"/v1/responses|not supported.{0,80} in /v1/chat/completions"
)
# Claude reuses a cached prompt prefix only where a request marks one
# (marked()); other models cache on their own.
CACHE_MARK = "claude" in MODEL.lower()
COMPACT_AT_TOKENS = int(os.environ.get("COMPACT_AT_TOKENS", "150000"))
# DJO²: minimum time (seconds) beyond the wrap-up window needed to run the verification pass
VERIFY_MIN_SEC = int(os.environ.get("DJO2_VERIFY_MIN_SEC", "600"))
# DJO²: independent review rounds after the answer, while plenty of time is left (team of roles, one model)
REVIEWS = int(os.environ.get("DJO2_REVIEWS", "2"))
REVIEW_MIN_SEC = int(os.environ.get("DJO2_REVIEW_MIN_SEC", "1800"))
REVIEW_MAX_SEC = int(os.environ.get("DJO2_REVIEW_MAX_SEC", "2400"))
REVIEW_PROMPT = """You are the independent checking engineer (DJO² review). Another engineer produced the deliverables for the task below; you have not seen their work or reasoning. Check it as a licensed reviewer would, using your tools: read the task and every file it provides that matters, the requirements ledger at /tmp/djo2_ledger.md if it exists, and every deliverable. Check: each deliverable exists at the exact path, in the requested format, opens with a standard reader and passes any schema or validator; every hard constraint holds, re-computed independently with code; the numbers are right and consistent across files; units and dimensions are right in every key formula (mm and m, kN and N, bar and Pa, line and phase values, kW and kVA); every governing result still holds at the unfavourable extreme of its inputs and in a limiting case with a known answer; every value the task does not give is stated as an assumption; nothing the task asks for is missing. Do NOT change any deliverable – only read and compute (scratch files go under /tmp). Finish with a numbered list of concrete defects, each with file, location and the correct value or fix, most severe first. If you find no defect that matters, answer exactly: NO DEFECTS.

The task:
"""
TOOL_RESULT_CHARS = 30_000
# MCP tools are offered as functions up to this many characters of JSON in all
DIRECT_MCP_CHARS = 40_000
# functions one request may offer (OpenAI's limit), the built-in four included
MAX_TOOLS = 128
KEEP_RECENT_RESULTS = 12
FINISH_MARGIN_SEC = 180
RETRY_WAITS = (5, 15, 30, 60, 120)
# How endpoints word an error saying the conversation no longer fits (xAI's:
# "maximum prompt length is N but the request contains M tokens"). OpenAI's
# error for too many tools ("'tools': array too long") does not match.
CONTEXT_FULL = re.compile(
    r"context.?(length|window|size|limit)|maximum context|too many"
    r" tokens|prompt is too long|maximum prompt length"
    r"|(input|prompt|request|messages?)\b[^.]{0,40}(too long|exceed)"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
# The context window and the prompt's share of it, as vLLM, OpenAI, Anthropic,
# Gemini and xAI word them in such an error.
WINDOW_RE = re.compile(
    r"maximum context length (?:is |of )?(\d+)"
    r"|context (?:window|length|size)(?: limit)?(?: is| of)? (\d+)"
    r"|tokens? > (\d+) maximum|maximum number of tokens allowed \((\d+)\)"
    r"|maximum prompt length is (\d+)",
    re.I,
)
PROMPT_RE = re.compile(
    r"(\d+) input tokens|(\d+) in the messages|prompt is too long: (\d+)"
    r"|input token count \((\d+)\)|request contains (\d+) tokens",
    re.I,
)
MIN_OUTPUT = 1024  # the fewest output tokens to ask for
# characters an unread tool result keeps, however full the context
UNREAD_KEEP = 600
# tokens left free in the window, since tokenizers count a little differently
CONTEXT_MARGIN = 1024
# How endpoints word an error refusing a parameter or value outright, unlike one
# that names a smaller maximum.
UNSUPPORTED = re.compile(
    r"unsupported|unrecogni[sz]ed|unknown|not supported|does not support|not"
    r" (allowed|permitted)"
    r"|extra (inputs|fields)|unexpected",
    re.I,
)
# The standard fields of a streamed tool call, of its function, and of a reply's
# delta. Any other field an endpoint sends goes back with the message: Gemini
# refuses a tool call without its thought signature, which comes in the call's
# extra_content.
CALL_FIELDS = {"index", "id", "type", "function"}
FUNCTION_FIELDS = {"name", "arguments"}
DELTA_FIELDS = {
    "role",
    "content",
    "tool_calls",
    "function_call",
    "refusal",
    "audio",
    "annotations",
    "reasoning_content",
    "reasoning",
}

client = openai.AsyncOpenAI(
    base_url=os.environ.get("MODEL_BASE_URL"),
    api_key=os.environ.get("MODEL_API_KEY") or "none",
    max_retries=0,
    timeout=900,
)

SYSTEM = """You are an expert engineer working on a task in a Linux container. Your tools act inside it: bash (it \
starts in {workdir}), read_file, write_file and edit_file. The container has no internet access.{mcp}

How to work (DJO² ledger-first method):
- Read the whole task, then look at the files you were given before choosing an approach.
- Before any design work, write a requirements ledger to /tmp/djo2_ledger.md (outside the work directory, it is not a deliverable): every deliverable (exact path, file name, format), every explicit constraint, which of them are HARD constraints (safety, code compliance, feasibility, physical limits), the design objective (e.g. minimise cost, weight or material), the units and the governing codes or standards the task names. Update the ledger as you learn.
- Grading logic you must respect: a deliverable that breaks any hard constraint loses most of its credit, however good the rest is. So first make every hard constraint hold with a clear, documented margin; only then optimise the objective as far as the constraints allow instead of stopping at a merely compliant design.
- Work in small, verified steps. Compute numbers with code rather than by hand, keep units explicit in every calculation, and cross-check each key result with an independent method or a limiting case.
- State assumptions explicitly in the deliverable when the task leaves something open, and choose the conservative option for safety-relevant values.
- Keep an assumptions register in the ledger: every value the task does not give (material property, load case, limit, safety factor, operating condition), its unit, its source and what changes if it is wrong. The assumptions that matter go into the deliverable. If a tool fails or data is missing, say exactly what is missing and go on with a stated fallback; never invent a measurement, a source or a check that did not run.
- When the task says how the result is checked (a time limit, a format, a test), check it that way yourself.
- Write each deliverable exactly where, under the name and in the format the task asks for. Write it early, then \
improve it.
- Produce office and binary formats (docx, xlsx, pdf, ...) with code, such as python3 and the libraries in the \
container, so they are real files of that format.
- Validate every structured deliverable against its standard before you finish, with the tools in the container: \
a JSON or CSV schema the task provides (jsonschema, or a script that checks every column and type), a model \
exchange format with its own validator (for example ifcopenshell.validate for IFC, or the library's own reader), \
a script by actually running it. A file that fails its schema usually scores zero, however good the engineering is. \
Reviewers read documents through standard readers: read every document deliverable back as text with one \
(python-docx for .docx, openpyxl for .xlsx, pdftotext for .pdf). Plain text saved under an office or PDF \
extension is unreadable to them; for a legacy .doc, write real Word content (for example a .docx made with \
python-docx, converted with LibreOffice if it is available) rather than plain text.
- Never move, rename or delete a deliverable once written. If the task also asks for an archive or package, build \
it from copies and keep every file at the exact path the task names.
- Before you finish, open every deliverable again and check that it is complete, readable and consistent with the numbers in your calculations, then tick off every line of the ledger with evidence.
- You have about {minutes} minutes in total; the time left is shown after the results of your tools.

When the work is done, answer without calling a tool: a short summary of what you delivered (the path of each file) \
and the key results. That answer is graded together with your files."""

MCP_DIRECT = """

The task also offers its own tools (the functions named <server>__<tool>)."""

MCP_CATALOG = """

The task also offers its own tools, listed below by server. Call mcp_find to see a tool's parameters, then mcp_call \
to run it.
{catalog}"""

VERIFY_PROMPT = """Before this answer is accepted, run one verification pass (DJO² gate). Read /tmp/djo2_ledger.md and, for every line, check the actual files: does each deliverable exist at the exact path, in the requested format, open without errors and pass its schema or validator (run it)? Is every hard constraint met with margin, re-computed with code from the final values in the deliverable (not from memory)? Are units, totals and references consistent across all files? Fix anything that fails, using your tools. Then answer again with the final summary of the deliverables and key results."""

# DJO² unit checker: written to /tmp/djo2_units.py in the task container (standard library only). It knows no task, only units.
UNITS = os.environ.get("DJO2_UNITS", "1") != "0"
UNITS_PATH = "/tmp/djo2_units.py"
UNITS_SOURCE = r'''"""Quantities with dimension check. from djo2_units import Q
q = Q(30, "kN/m") * Q(6, "m")**2 / 8;  q.to("kN*m") -> 135.0;  adding or comparing different dimensions raises UnitError.
psf, pcf, plf, klf are forces per area, volume, length; mass density is lbm/ft^3. rpm is 1/s (turns): multiply by 2*pi for rad/s."""
import math, re
class UnitError(ValueError): pass
# base: m kg s A K mol cd
def _d(**k): return tuple(k.get(b, 0) for b in ("m", "kg", "s", "A", "K", "mol", "cd"))
_N, _J, _W, _PA, _V = _d(kg=1, m=1, s=-2), _d(kg=1, m=2, s=-2), _d(kg=1, m=2, s=-3), _d(kg=1, m=-1, s=-2), _d(kg=1, m=2, s=-3, A=-1)
_L, _A2, _V3, _T, _M = _d(m=1), _d(m=2), _d(m=3), _d(s=1), _d(kg=1)
_LBF = 4.4482216152605
U = {"1": (1, _d()), "rad": (1, _d()), "deg": (math.pi/180, _d()), "%": (0.01, _d()),
 "m": (1, _L), "g": (1e-3, _M), "s": (1, _T), "A": (1, _d(A=1)), "K": (1, _d(K=1)), "mol": (1, _d(mol=1)), "cd": (1, _d(cd=1)), "lm": (1, _d(cd=1)), "lx": (1, _d(cd=1, m=-2)),
 "N": (1, _N), "J": (1, _J), "W": (1, _W), "Pa": (1, _PA), "V": (1, _V), "VA": (1, _W), "var": (1, _W), "Hz": (1, _d(s=-1)), "C": (1, _d(A=1, s=1)),
 "ohm": (1, _d(kg=1, m=2, s=-3, A=-2)), "S": (1, _d(kg=-1, m=-2, s=3, A=2)), "F": (1, _d(kg=-1, m=-2, s=4, A=2)), "H": (1, _d(kg=1, m=2, s=-2, A=-2)), "T": (1, _d(kg=1, s=-2, A=-1)),
 "Wh": (3600, _J), "bar": (1e5, _PA), "L": (1e-3, _V3), "l": (1e-3, _V3), "t": (1e3, _M), "tonne": (1e3, _M), "ha": (1e4, _A2), "atm": (101325, _PA),
 "min": (60, _T), "h": (3600, _T), "hr": (3600, _T), "day": (86400, _T), "rpm": (1/60, _d(s=-1)),
 "in": (0.0254, _L), "ft": (0.3048, _L), "yd": (0.9144, _L), "mi": (1609.344, _L), "sf": (0.3048**2, _A2), "cf": (0.3048**3, _V3), "cy": (0.9144**3, _V3), "acre": (4046.8564224, _A2),
 "lb": (0.45359237, _M), "lbm": (0.45359237, _M), "lbf": (_LBF, _N), "kip": (1e3*_LBF, _N), "ton_us": (907.18474, _M), "psi": (_LBF/0.0254**2, _PA), "ksi": (1e3*_LBF/0.0254**2, _PA),
 "psf": (_LBF/0.3048**2, _PA), "ksf": (1e3*_LBF/0.3048**2, _PA), "pcf": (_LBF/0.3048**3, _d(kg=1, m=-2, s=-2)), "plf": (_LBF/0.3048, _d(kg=1, s=-2)), "klf": (1e3*_LBF/0.3048, _d(kg=1, s=-2)),
 "gal": (3.785411784e-3, _V3), "gpm": (3.785411784e-3/60, _d(m=3, s=-1)), "cfm": (0.3048**3/60, _d(m=3, s=-1)), "cfs": (0.3048**3, _d(m=3, s=-1)), "hp": (745.69987158227, _W),
 "Btu": (1055.05585262, _J), "ton_refrigeration": (3516.8528420667, _W), "R": (5/9, _d(K=1)), "inH2O": (249.08891, _PA), "inHg": (3386.389, _PA)}
P = {"G": 1e9, "M": 1e6, "k": 1e3, "h": 1e2, "c": 1e-2, "d": 1e-1, "m": 1e-3, "u": 1e-6, "µ": 1e-6, "n": 1e-9}
PREFIXED = {"m", "g", "s", "A", "K", "mol", "N", "J", "W", "Pa", "V", "VA", "var", "Hz", "C", "ohm", "S", "F", "H", "T", "Wh", "bar", "L", "l", "lm", "cd"}
def unit(text):
  """Factor to SI and dimension of e.g. "kN*m", "N/mm^2", "W/(m^2*K)", "kg m^-3"."""
  t = text.strip().replace("·", "*").replace("²", "^2").replace("³", "^3").replace("**", "^").replace("Ω", "ohm")
  if t in ("degC", "°C", "degF", "°F"): raise UnitError("absolute temperature: use celsius(x) or fahrenheit(x); for differences use K or R")
  toks = re.findall(r"[A-Za-zµ%_][A-Za-z0-9µ_]*|\^\s*[-+]?\d+(?:\.\d+)?|[*/()]|1", t)
  if re.sub(r"\s+", "", t) != re.sub(r"\s+", "", "".join(toks)): raise UnitError("cannot read unit %r" % text)
  pos = 0
  def atom():
    nonlocal pos
    if pos >= len(toks): raise UnitError("incomplete unit %r" % text)
    k = toks[pos]; pos += 1
    if k == "(":
      r = expr()
      if pos >= len(toks) or toks[pos] != ")": raise UnitError("missing ) in %r" % text)
      pos += 1
    elif k in U: r = U[k]
    elif k[0] in P and k[1:] in PREFIXED: r = (P[k[0]]*U[k[1:]][0], U[k[1:]][1])
    else: raise UnitError("unknown unit %r" % k)
    if pos < len(toks) and toks[pos][0] == "^":
      e = float(toks[pos][1:]); pos += 1; r = (r[0]**e, tuple(x*e for x in r[1]))
    return r
  def expr():
    nonlocal pos
    f, d = atom()
    while pos < len(toks) and toks[pos] != ")":
      sign = 1
      if toks[pos] in "*/": sign = 1 if toks[pos] == "*" else -1; pos += 1
      g, e = atom(); f *= g**sign; d = tuple(a + sign*b for a, b in zip(d, e))
    return f, d
  r = expr()
  if pos != len(toks): raise UnitError("cannot read unit %r" % text)
  return r
class Q:
  def __init__(self, value, u="1", _si=None):
    self.si, self.dim = _si if _si else (value*unit(u)[0], unit(u)[1])
  @staticmethod
  def _of(x): return x if isinstance(x, Q) else Q(x)
  def _new(self, si, dim): return Q(0, _si=(si, tuple(round(d, 9) for d in dim)))
  def _same(self, o):
    o = Q._of(o)
    if any(abs(a - b) > 1e-9 for a, b in zip(self.dim, o.dim)): raise UnitError("dimensions differ: %r and %r" % (self, o))
    return o
  def to(self, u):
    f, d = unit(u); self._same(self._new(f, d)); return self.si/f
  def __add__(self, o): return self._new(self.si + self._same(o).si, self.dim)
  __radd__ = __add__
  def __neg__(self): return self._new(-self.si, self.dim)
  def __abs__(self): return self._new(abs(self.si), self.dim)
  def __sub__(self, o): return self + (-self._same(o))
  def __rsub__(self, o): return (-self) + o
  def __mul__(self, o): o = Q._of(o); return self._new(self.si*o.si, [a + b for a, b in zip(self.dim, o.dim)])
  __rmul__ = __mul__
  def __truediv__(self, o): o = Q._of(o); return self._new(self.si/o.si, [a - b for a, b in zip(self.dim, o.dim)])
  def __rtruediv__(self, o): return Q._of(o)/self
  def __pow__(self, n): return self._new(self.si**n, [a*n for a in self.dim])
  def sqrt(self): return self**0.5
  def __float__(self): return self.to("1")
  def __eq__(self, o): return self.si == self._same(o).si
  def __lt__(self, o): return self.si < self._same(o).si
  def __le__(self, o): return self.si <= self._same(o).si
  def __gt__(self, o): return self.si > self._same(o).si
  def __ge__(self, o): return self.si >= self._same(o).si
  __hash__ = None
  def __repr__(self): return "%.6g [%s]" % (self.si, " ".join("%s^%g" % p for p in zip(("m","kg","s","A","K","mol","cd"), self.dim) if p[1]) or "-")
def celsius(x): return Q(x + 273.15, "K")
def fahrenheit(x): return Q((x + 459.67)*5/9, "K")
'''
UNITS_HINT = """

Unit checker: /tmp/djo2_units.py is ready for your scripts (sys.path.insert(0, "/tmp"); from djo2_units import Q). \
Q(30, "kN/m") * Q(6, "m")**2 / 8 gives a quantity, .to("kN*m") its number in that unit; adding, comparing or converting \
different dimensions raises an error. It knows SI and US customary units. Use it for every formula whose result goes into a deliverable or \
decides a hard constraint. If it raises, the formula or an input unit is wrong: find the mistake, do not strip the units. Empirical \
code formulas that are only valid in fixed units: convert the inputs with .to(...), compute with plain numbers, attach the unit again."""

# DJO² delivery gate: the harness itself looks at what the agent left behind, instead of trusting its summary.
DELIVERY = os.environ.get("DJO2_DELIVERY", "1") != "0"
DELIVERY_NUDGES = 2  # times an answer is sent back because no file, or a damaged one, was found
START_MARK = "/tmp/.djo2_start"
# Lists files written since the task started: "W" in the work directory, "S" documents outside it (strays), "B" files
# in the work directory that are empty or do not open. Needs only sh and find; the open test needs python3.
DELIVERY_SCRIPT = r"""
[ -e /tmp/.djo2_start ] || exit 3
find . -xdev \( -name .git -o -name __pycache__ -o -name node_modules -o -name .venv \) -prune -o -type f -newer /tmp/.djo2_start -print 2>/dev/null | head -200 | sed 's/^/W /'
here=$(pwd -P)
for d in /tmp "$HOME"; do
  case "$here/" in "$d"/*) continue;; esac
  find "$d" -xdev -maxdepth 4 -path "$here" -prune -o -type f -newer /tmp/.djo2_start \( -name '*.docx' -o -name '*.xlsx' -o -name '*.pdf' -o -name '*.csv' -o -name '*.ifc' -o -name '*.dxf' -o -name '*.md' -o -name '*.json' -o -name '*.pptx' \) ! -name 'djo2_*' -print 2>/dev/null | head -20 | sed 's/^/S /'
done
command -v python3 >/dev/null 2>&1 || exit 0
python3 - <<'PY'
import json, os, zipfile
mark = os.path.getmtime("/tmp/.djo2_start"); seen = 0
for base, dirs, files in os.walk("."):
    dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", "node_modules", ".venv")]
    for name in files:
        path = os.path.join(base, name)
        try:
            st = os.stat(path)
            if st.st_mtime <= mark or seen >= 200:
                continue
            seen += 1
            low, why = name.lower(), ""
            if st.st_size == 0:
                why = "empty" if not low.endswith((".py", ".lock", ".log")) and not name.startswith(".") else ""
            elif low.endswith((".docx", ".xlsx", ".pptx", ".zip")):
                with zipfile.ZipFile(path) as z:
                    why = "damaged archive" if st.st_size < 50_000_000 and z.testzip() else ""
            elif low.endswith(".json") and st.st_size < 20_000_000:
                with open(path, encoding="utf-8-sig") as f:
                    json.load(f)
            elif low.endswith(".pdf"):
                with open(path, "rb") as f:
                    why = "" if b"%PDF-" in f.read(1024) else "not a PDF"
        except (OSError, ValueError, zipfile.BadZipFile) as exc:
            why = f"does not open: {type(exc).__name__}"
        if why:
            print("B", path, "(" + why + ")")
PY
"""

SUMMARY_PROMPT = """The conversation is getting long, so the earlier turns will be removed. Write notes that let you \
continue without them: what the task requires, what you found in the files, every file you created or changed (with \
its path and state), the numbers and decisions so far, and what remains to do. Be specific."""


def tool(
    name: str, description: str, required: list[str], **properties: Any
) -> dict[str, Any]:
  """Builds an OpenAI function-tool definition dictionary.

  Args:
    name: Tool function name.
    description: Human-readable tool description.
    required: List of required parameter names.
    **properties: Parameter JSON Schema definitions keyed by parameter name.

  Returns:
    An OpenAI function-tool specification dictionary.
  """
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": properties,
              "required": required,
          },
      },
  }


TOOLS = [
    tool(
        "bash",
        "Run a bash command in the task container and return its exit code and"
        " output. Each call starts a new shell in the working directory: only"
        " files persist between calls.",
        ["command"],
        command={"type": "string"},
        timeout_sec={
            "type": "integer",
            "description": (
                "Stop the command after this many seconds (default 120)."
            ),
        },
    ),
    tool(
        "read_file",
        "Read a text file from the task container.",
        ["path"],
        path={"type": "string"},
    ),
    tool(
        "write_file",
        "Create or overwrite a file in the task container; parent directories"
        " are created.",
        ["path", "content"],
        path={"type": "string"},
        content={"type": "string"},
        append={
            "type": "boolean",
            "description": (
                "Add to the end of the file instead (write a large file in"
                " parts)."
            ),
        },
    ),
    tool(
        "edit_file",
        "Replace exact text in a file. old_text must occur exactly once unless"
        " replace_all is true.",
        ["path", "old_text", "new_text"],
        path={"type": "string"},
        old_text={"type": "string"},
        new_text={"type": "string"},
        replace_all={"type": "boolean"},
    ),
]
MCP_TOOLS = [
    tool(
        "mcp_find",
        "Show the description and parameters of the task's own tools that match"
        " a query.",
        ["query"],
        query={
            "type": "string",
            "description": "A tool name, or words describing what you need.",
        },
    ),
    tool(
        "mcp_call",
        "Run one of the task's own tools.",
        ["tool", "arguments"],
        tool={"type": "string", "description": "The tool's name as listed."},
        arguments={"type": "object"},
    ),
]


def clip(text: str, limit: int = TOOL_RESULT_CHARS) -> str:
  """Truncates `text` in the middle if it exceeds `limit` characters.

  Args:
    text: String to clip.
    limit: Maximum character length before truncation.

  Returns:
    The original string if within `limit`, or a middle-truncated string.
  """
  if len(text) <= limit:
    return text
  head = limit * 2 // 3
  return (
      f"{text[:head]}\n[... {len(text) - limit} characters cut"
      f" ...]\n{text[-(limit - head):]}"
  )


def parse_arguments(call: dict[str, Any]) -> dict[str, Any] | str:
  """Parses a tool call's arguments into a dict or returns an error string.

  Rewrites `call["arguments"]` as canonical JSON (`"{}"` when invalid) because
  endpoints reject conversations containing malformed tool-call arguments.

  Args:
    call: Tool-call dictionary with an `arguments` JSON string field.

  Returns:
    The parsed arguments dictionary, or an error string for the model.
  """

  def reject(constant):
    raise ValueError(f"{constant} is not valid JSON")

  try:
    args = json.loads(call["arguments"] or "{}", parse_constant=reject)
    if not isinstance(args, dict):
      raise ValueError("the arguments must be a JSON object")
    call["arguments"] = (
        json.dumps(args, ensure_ascii=False)
        .encode("utf-8", "replace")
        .decode("utf-8")
    )
    return args
  except ValueError as exc:
    call["arguments"] = "{}"
    return (
        f"error: the arguments are not a valid JSON object ({exc}); send the"
        " call again"
    )


def unique_name(name: str, taken: Any) -> str:
  """Truncates `name` to 64 chars and appends `_2`, `_3`, ... if in `taken`.

  Args:
    name: Desired function name.
    taken: Collection or mapping of already-used function names.

  Returns:
    A unique function name of at most 64 characters.
  """
  candidate, n = name[:64], 1
  while candidate in taken:
    n += 1
    candidate = f"{name[:63 - len(str(n))]}_{n}"
  return candidate


def visible(text: str) -> str:
  """Strips `<think>...</think>` reasoning blocks from `text`.

  Args:
    text: Assistant response content string.

  Returns:
    The trimmed response text with inline `<think>` blocks removed.
  """
  return re.sub(r"<think>.*?(</think>|$)", "", text or "", flags=re.S).strip()


def extra_fields(part: Any, known: set[str]) -> dict[str, Any]:
  """Extracts non-null extra fields from a streamed SDK object `part`.

  The OpenAI SDK stores undeclared provider fields in `part.model_extra`.

  Args:
    part: Streamed Pydantic model object (delta, tool call, or function).
    known: Set of standard field names to exclude.

  Returns:
    Dictionary of extra fields not in `known` whose values are not `None`.
  """
  fields = getattr(part, "model_extra", None) or {}
  return {k: v for k, v in fields.items() if k not in known and v is not None}


def merged(old: Any, new: Any, key: str = "") -> Any:
  """Merges a single delta's extra field value `new` into `old`.

  Merges dictionaries key-by-key, concatenates lists, and replaces scalars.
  Delegates `thinking_blocks` lists to `thinking_blocks()`.

  Args:
    old: Accumulated field value so far.
    new: Incoming delta field value.
    key: Field name being merged.

  Returns:
    The merged field value.
  """
  if key == "thinking_blocks" and isinstance(new, list):
    return thinking_blocks(old if isinstance(old, list) else [], new)
  if isinstance(old, dict) and isinstance(new, dict):
    return {**old, **{k: merged(old.get(k), v, k) for k, v in new.items()}}
  if isinstance(old, list) and isinstance(new, list):
    return old + new
  return new


def thinking_blocks(
    blocks: list[dict[str, Any]], new: list[Any]
) -> list[dict[str, Any]]:
  """Accumulates streamed Claude `thinking_blocks` deltas.

  Joins consecutive deltas into the current block until a `signature` closes it;
  redacted blocks (containing `data`) arrive whole and are kept separate.

  Args:
    blocks: Existing list of accumulated thinking blocks.
    new: New list of thinking block deltas from the stream chunk.

  Returns:
    Updated list of thinking block dictionaries.
  """
  out = [dict(b) for b in blocks]
  for b in new:
    if not isinstance(b, dict):
      continue
    last = out[-1] if out else None
    if (
        last is None
        or last.get("signature")
        or last.get("data")
        or b.get("data")
        or last.get("type") != b.get("type")
    ):
      out.append(dict(b))
      continue
    last["thinking"] = (last.get("thinking") or "") + (b.get("thinking") or "")
    if b.get("signature"):
      last["signature"] = b["signature"]
  return out


def signed(block: Any) -> bool:
  """Returns whether `block` has a `signature` or redacted `data` field.

  Args:
    block: Candidate thinking block dictionary.

  Returns:
    `True` if Claude will accept `block` in a subsequent turn, else `False`.
  """
  return isinstance(block, dict) and bool(
      block.get("signature") or block.get("data")
  )


def drop_thinking(
    message: dict[str, Any], unless: Any = lambda block: False
) -> dict[str, Any]:
  """Filters `thinking_blocks` in `message`, keeping blocks matching `unless`.

  Args:
    message: Assistant message dictionary to modify in place.
    unless: Predicate `unless(block)` returning `True` for blocks to keep.

  Returns:
    The modified `message` dictionary.
  """
  if isinstance(message.get("thinking_blocks"), list):
    message["thinking_blocks"] = [
        b for b in message["thinking_blocks"] if unless(b)
    ]
  fields = message.get("provider_specific_fields")
  if isinstance(fields, dict) and isinstance(
      fields.get("thinking_blocks"), list
  ):
    message["provider_specific_fields"] = {
        **fields,
        "thinking_blocks": [b for b in fields["thinking_blocks"] if unless(b)],
    }
  return message


def marked(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  """Returns the messages a Chat Completions call sends.

  For Claude, this is a copy whose system prompt and newest message carry
  `cache_control` (2 of Claude's 4 cache breakpoints), so every turn reads the
  conversation so far from the cache instead of paying for all of it again.
  The stored conversation stays as it is.

  Args:
    messages: The conversation so far.

  Returns:
    `messages` itself for other models, or the marked copy for Claude.
  """
  if not CACHE_MARK:
    return messages
  out = list(messages)
  for i in {0, len(out) - 1}:
    m, content = out[i], out[i].get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    else:
      out[i] = {**m, "cache_control": {"type": "ephemeral"}}
  return out


def response_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  """Converts Chat Completions messages into Responses API input items.

  Assistant turns produced by the Responses API are replayed using their saved
  output items (including encrypted reasoning). Each function call takes its id
  and name from the turn's stored tool call, and its arguments as
  `parse_arguments` rewrote them.

  Args:
    messages: Conversation messages in Chat Completions format.

  Returns:
    The `input` list for a Responses API call.
  """
  items = []
  for m in messages:
    if m["role"] == "tool":
      items.append({
          "type": "function_call_output",
          "call_id": m["tool_call_id"],
          "output": m["content"],
      })
    elif m["role"] != "assistant":
      items.append({"role": m["role"], "content": m["content"]})
    elif "output_items" in m:
      calls = iter(m.get("tool_calls") or [])
      for item in m["output_items"]:
        call = None
        if item.get("type") == "function_call":
          call = next(calls, None)
        if call:
          item = {
              **item,
              "call_id": call["id"],
              "name": call["function"]["name"],
              "arguments": call["function"]["arguments"],
          }
        items.append(item)
    else:
      if m.get("content"):
        items.append({"role": "assistant", "content": m["content"]})
      items += [
          {
              "type": "function_call",
              "call_id": c["id"],
              "name": c["function"]["name"],
              "arguments": c["function"]["arguments"],
          }
          for c in m.get("tool_calls") or []
      ]
  return items


def chat_usage(usage: Any) -> Any:
  """Returns Responses API `usage` in the shape `record` and `report` read.

  Args:
    usage: A Responses API usage object, or None.

  Returns:
    An object with `prompt_tokens`, `completion_tokens` and
    `prompt_tokens_details.cached_tokens`, as Chat Completions reports them, or
    None.
  """
  if usage is None:
    return None
  details = getattr(usage, "input_tokens_details", None)
  return types.SimpleNamespace(
      prompt_tokens=usage.input_tokens or 0,
      completion_tokens=usage.output_tokens or 0,
      prompt_tokens_details=types.SimpleNamespace(
          cached_tokens=getattr(details, "cached_tokens", 0) or 0
      ),
  )


class MCPServer(taskbridge.MCPClient):
  """Client wrapper for a single task MCP server and its discovered tools."""

  def __init__(self, session: taskbridge.Session, spec: dict[str, Any]):
    super().__init__(session, spec["url"], client="custom-harness")
    self.name = spec["name"]
    self.tools: list[dict[str, Any]] = []

  async def start(self) -> None:
    """Initializes the MCP session and fetches the server's tool list."""
    await self.initialize()
    self.tools = await self.list_tools()

  async def call(self, name: str, arguments: dict[str, Any]) -> str:
    """Calls tool `name` on the MCP server and formats the result as text.

    Args:
      name: Unprefixed MCP tool name on this server.
      arguments: Tool input arguments dictionary.

    Returns:
      Formatted text output (prefixed with `error: ` if `isError` is set).
    """
    result = await self.call_tool(name, arguments)
    parts = []
    content = (
        result.get("content") if isinstance(result.get("content"), list) else []
    )
    for item in content:
      kind = item.get("type") if isinstance(item, dict) else None
      if kind == "text":
        parts.append(str(item.get("text", "")))
      elif kind == "resource":
        parts.append(json.dumps(item.get("resource"))[:TOOL_RESULT_CHARS])
      elif kind == "resource_link":  # its uri, name and mimeType
        parts.append(json.dumps(item)[:TOOL_RESULT_CHARS])
      else:
        parts.append(f"[{kind or 'unknown'} content not shown]")
    if not parts and result.get("structuredContent") is not None:
      parts.append(json.dumps(result["structuredContent"]))
    text = "\n".join(parts) or "(no content)"
    return f"error: {text}" if result.get("isError") else text


class Reply:
  """Accumulates a streamed chat-completion response and its tool calls."""

  def __init__(self):
    self.text, self.reasoning, self.calls, self.usage, self.finish = (
        "",
        "",
        {},
        None,
        None,
    )
    self.extra = {}  # fields beyond DELTA_FIELDS, sent back with the message
    self._by_index, self._by_id, self._last = {}, {}, None

  def add_call(self, part: Any) -> None:
    """Adds one streamed tool-call delta to the accumulated calls.

    Groups deltas by `index`, or by `id` when an endpoint omits or reuses
    `index`. Deltas with neither continue the most recent call unless
    `_another_call` detects a new call boundary. Preserves provider-specific
    extra fields on both the call and its `function`.

    Args:
      part: Streamed tool-call delta object from a completion chunk.
    """
    index, call_id = (
        getattr(part, "index", None),
        getattr(part, "id", None) or "",
    )
    function = getattr(part, "function", None)
    name = (getattr(function, "name", None) or "") if function else ""
    key = self._by_index.get(index) if index is not None else None
    if (
        key is not None
        and call_id
        and self.calls[key]["id"] not in ("", call_id)
    ):
      key = None
    if (
        key is not None
        and not call_id
        and name
        and self._another_call(self.calls[key], name)
    ):
      key = None
    if key is None and call_id:
      key = self._by_id.get(call_id)
    if (
        key is None
        and index is None
        and not call_id
        and self._last is not None
        and not (name and self._another_call(self.calls[self._last], name))
    ):
      key = self._last
    if key is None:
      key = len(self.calls)
      self.calls[key] = {
          "id": "",
          "name": "",
          "arguments": "",
          "extra": {},
          "function_extra": {},
      }
    if index is not None:
      self._by_index[index] = key
    if call_id:
      self._by_id[call_id] = key
    call = self.calls[key]
    call["id"] = call["id"] or call_id
    call["name"] = call["name"] or name
    call["arguments"] += (
        (getattr(function, "arguments", None) or "") if function else ""
    )
    call["extra"] = merged(call["extra"], extra_fields(part, CALL_FIELDS))
    if function:
      call["function_extra"] = merged(
          call["function_extra"], extra_fields(function, FUNCTION_FIELDS)
      )
    self._last = key

  @staticmethod
  def _another_call(call: dict[str, Any], name: str) -> bool:
    """Checks whether a nameless-ID delta for `name` starts a new tool call.

    Returns `True` when `call` already has a function name and either `name`
    differs or `call["arguments"]` is already a complete JSON object.

    Args:
      call: Currently accumulating tool-call dictionary.
      name: Function name on the incoming delta.

    Returns:
      `True` if the delta begins a separate tool call, else `False`.
    """
    if not call["name"]:
      return False
    if name != call["name"]:
      return True
    try:
      return isinstance(json.loads(call["arguments"]), dict)
    except ValueError:
      return False

  def message(self) -> dict[str, Any]:
    """Builds the assistant message dict for the conversation history.

    Preserves provider-specific fields while stripping unsigned thinking blocks
    that Claude would reject.

    Returns:
      The formatted assistant message dictionary.
    """
    message = {**self.extra, "role": "assistant", "content": self.text or None}
    if self.calls:
      message["tool_calls"] = [
          {
              **c["extra"],
              "id": c["id"],
              "type": "function",
              "function": {
                  **c["function_extra"],
                  "name": c["name"],
                  "arguments": c["arguments"],
              },
          }
          for c in self.calls.values()
      ]
    if self.reasoning:
      message["reasoning_content"] = self.reasoning
    return drop_thinking(message, unless=signed)


class OutOfTime(Exception):  # pylint: disable=g-bad-exception-name
  """Raised when retrying a failed model call would exceed the time budget."""


class CutOff(asyncio.TimeoutError):  # pylint: disable=g-bad-exception-name
  """Raised when a streamed reply is cut off by its per-call deadline."""


class StreamBadRequest(openai.OpenAIError):  # pylint: disable=g-bad-exception-name
  """Raised when an SSE stream reports a non-retryable bad request error.

  OpenAI streams report errors via `type` and `code` strings (such as
  `invalid_request_error` or `context_length_exceeded`) instead of an HTTP 400
  status. Treating them as 400-equivalent allows `remedy()` to adjust the
  request rather than retrying it unchanged.
  """


# `type` or `code` values of an in-stream error that mark a bad request
BAD_REQUEST = frozenset({
    "invalid_request_error",
    "context_length_exceeded",
    "invalid_value",
    "invalid_prompt",
})


def stream_error(error: Any) -> openai.OpenAIError:
  """Classifies an in-stream error object as a bad request or a truncated stream.

  Args:
    error: Error object or dict reported inside an SSE stream.

  Returns:
    `StreamBadRequest` if the error type, code, or message indicates an invalid
    request or context overflow; otherwise `StreamCut` so the call is retried.
  """
  def field(name: str) -> Any:
    if isinstance(error, dict):
      return error.get(name)
    return getattr(error, name, None)

  message = str(field("message") or "")
  named = {field("type"), field("code")} & BAD_REQUEST
  if named or CONTEXT_FULL.search(message):
    return StreamBadRequest(message)
  return StreamCut(f"the stream reported an error: {message}")


class StreamCut(openai.OpenAIError):  # pylint: disable=g-bad-exception-name
  """Raised when an SSE stream ends before reporting a finish reason.

  Indicates a dropped connection, proxy timeout, or transient in-stream error.
  The partial response is discarded and the call is retried.
  """


class Agent:
  """Manages the conversation, tool execution, and context compaction loop."""

  def __init__(self, session: taskbridge.Session):
    self.session = session
    self.tools = list(TOOLS)
    self.mcp: dict[str, tuple[MCPServer, dict[str, Any]]] = {}
    self.messages: list[dict[str, Any]] = []
    self.prompt_tokens = 0
    # Each call asks for output_limit(): output_ceiling (MAX_OUTPUT_TOKENS,
    # lowered by shrink_output when the endpoint refuses that many), or less
    # when the context window has less room beside the prompt.
    self.output_ceiling = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
    self.verified = os.environ.get("DJO2_VERIFY", "1") == "0"  # one ledger verification pass per task
    self.reviews = 0  # independent review rounds done
    self.delivery_nudges = 0  # answers sent back by the delivery gate
    self.delivery_due: list[float] = []  # seconds left at which to warn that nothing is delivered yet
    self.worked = False  # whether any tool ran: without it a dead endpoint is an error, not an answer
    self.context_window: int | None = None  # learned from a context-full error
    self.max_output = self.output_ceiling  # the limit the last call asked for
    # max_tokens once an endpoint refuses this one
    self.token_limit = "max_completion_tokens"
    # empty once an endpoint refuses it
    self.effort = {"reasoning_effort": EFFORT}
    # whether calls go to the Responses API rather than Chat Completions
    self.responses = MODEL.lower().startswith(RESPONSES_MODELS)
    self.finish_margin = FINISH_MARGIN_SEC

  async def run(self) -> str:
    """Runs the agent tool-calling loop until the task is complete.

    Returns:
      The final summary message produced by the agent.
    """
    mcp = await self.connect_mcp()
    left = self.session.time_left()
    # time kept for the final summary: FINISH_MARGIN_SEC, or a quarter of a
    # short task's time
    self.finish_margin = (
        FINISH_MARGIN_SEC
        if left is None
        else min(FINISH_MARGIN_SEC, max(left, 0) / 4)
    )
    self.messages = [
        {
            "role": "system",
            "content": SYSTEM.format(
                workdir=self.session.workdir,
                mcp=mcp,
                minutes=int(left / 60) if left else "unlimited",
            ),
        },
        {"role": "user", "content": self.session.instruction},
    ]
    if UNITS and await self.install_units():
      self.messages[0]["content"] += UNITS_HINT
    if DELIVERY:
      await self.mark_start()
      if left is not None:
        self.delivery_due = [left * 0.65, left * 0.4, left * 0.15]
    # head: the text of an answer cut off at the output limit
    nudges, head = 0, ""
    while True:
      left = self.session.time_left()
      if left is not None and left < self.finish_margin:
        return await self.finish("Time is almost up.")
      try:
        reply = await self.complete(head=head)
      except OutOfTime:
        return await self.finish(
            "Time is almost up, and the model is not answering."
        )
      # what it streamed is the answer if the summary call fails too
      except CutOff:
        return await self.finish("Time is almost up.")
      except (openai.OpenAIError, StreamCut) as exc:
        # DJO²: a model that stops answering must not discard finished files (the run would count as crashed)
        if not self.worked:
          raise
        await self.session.log(f"DJO² model gave up, closing with the files delivered: {type(exc).__name__}")
        return await self.finish("The model endpoint failed.")
      arguments = [parse_arguments(call) for call in reply.calls.values()]
      if reply.text or reply.calls:
        # A turn with neither (its output went to hidden reasoning, or a content
        # filter stopped it) is not sent back: endpoints refuse an assistant
        # message with null content and no tool calls.
        self.messages.append(reply.message())
      text = visible(head + reply.text)
      if text:
        self.session.final_message = text
      if not reply.calls:
        if visible(reply.text) and reply.finish == "length":
          # cut off at the output limit: ask for the rest, and reset the
          # empty-turn count
          nudges, head = 0, head + reply.text
          self.messages.append({
              "role": "user",
              "content": (
                  f"Your reply was cut off at the {self.max_output}-token"
                  " output limit. Continue where it stopped, and put long"
                  " content in files with write_file rather than in a reply."
              ),
          })
          continue
        if visible(reply.text) and not self.verified and self.time_for_verification():
          # DJO² gate: one verification pass against the requirements ledger before the answer is final
          self.verified = True
          self.messages.append({"role": "user", "content": VERIFY_PROMPT + await self.delivery_report()})
          continue
        if visible(reply.text) and self.reviews < REVIEWS and self.time_for_review():
          # DJO² team: an independent reviewer (fresh context, same model) checks the work; the author fixes
          self.reviews += 1
          findings = await self.review()
          if findings and "NO DEFECTS" not in findings.upper()[:200]:
            self.messages.append({
                "role": "user",
                "content": (
                    "An independent checking engineer reviewed your deliverables and reports these defects:\n"
                    + findings[:12000]
                    + "\n\nFix every defect that is real (verify each one with your tools first), keep all files at "
                    "their exact paths, update /tmp/djo2_ledger.md, then answer again with the final summary."
                ),
            })
            continue
        if visible(reply.text) and self.delivery_nudges < DELIVERY_NUDGES and self.time_to_deliver():
          problem = await self.delivery_problem()
          if problem:
            self.delivery_nudges += 1
            self.messages.append({"role": "user", "content": problem})
            continue
        if visible(reply.text) or nudges >= 2:
          return text or self.session.final_message
        nudges += 1  # only consecutive empty turns end the run
        self.messages.append({
            "role": "user",
            "content": (
                "Continue the task; when it is done, answer with "
                "your summary of the deliverables."
            ),
        })
        continue
      nudges, head = 0, ""
      for call, args in zip(reply.calls.values(), arguments):
        result = (
            await self.run_tool(call["name"], args)
            if isinstance(args, dict)
            else args
        )
        self.worked = True
        if reply.finish == "length" and isinstance(args, str):
          result += (
              f" Your reply hit the {self.max_output}-token output limit; write"
              " large files in parts."
          )
        self.messages.append(
            {"role": "tool", "tool_call_id": call["id"], "content": result}
        )
      left = self.session.time_left()
      if left is not None:
        self.messages[-1]["content"] += f"\n[{int(left // 60)} minutes left]" + await self.delivery_warning(left)
      if self.prompt_tokens > self.compact_at():
        await self.compact()

  async def install_units(self) -> bool:
    """Puts the unit checker into the container and proves that it runs there. Without python3 the task goes on without it."""
    try:
      await self.session.write_file(UNITS_PATH, UNITS_SOURCE)
      r = await self.session.exec(f"python3 -c 'import sys; sys.path.insert(0, \"/tmp\"); from djo2_units import Q; print(Q(1, \"kN/m\") * Q(2, \"m\") == Q(2, \"kN\"))'", 30)
      return r.get("exit_code") == 0 and "True" in str(r.get("output"))
    except (taskbridge.TaskError, KeyError, TypeError, ValueError) as exc:
      await self.session.log(f"DJO² unit checker off: {str(exc)[:200]}")
      return False

  async def mark_start(self) -> None:
    """Creates the time stamp that tells files the agent wrote from files the task came with."""
    try:
      # one second back: file systems with coarse time stamps must not hide the first file
      await self.session.exec(f"touch -d '1 second ago' {START_MARK} 2>/dev/null || touch {START_MARK}", 30)
    except (taskbridge.TaskError, KeyError) as exc:
      await self.session.log(f"DJO² delivery gate off: {str(exc)[:200]}")

  async def delivery(self) -> dict[str, list[str]] | None:
    """Returns the files written since the start as {"W": work directory, "S": strays, "B": damaged}, None if unknown."""
    if not DELIVERY:
      return None
    try:
      result = await self.session.exec(DELIVERY_SCRIPT, 60)
    except (taskbridge.TaskError, KeyError):
      return None
    if result.get("exit_code") != 0 or result.get("timed_out"):
      return None
    found: dict[str, list[str]] = {"W": [], "S": [], "B": []}
    for line in str(result.get("output") or "").splitlines():
      if line[:2] in ("W ", "S ", "B "):
        found[line[0]].append(line[2:])
    return found

  def time_to_deliver(self) -> bool:
    """True if enough time remains to write or repair a file before the wrap-up window."""
    left = self.session.time_left()
    return left is None or left > self.finish_margin + 120

  async def delivery_report(self) -> str:
    """Returns the harness's own file listing, to check the ledger against."""
    found = await self.delivery()
    if found is None:
      return ""
    text = (
        f"\n\nFiles the harness finds in {self.session.workdir} that were written or changed since the start:\n"
        + ("\n".join(found["W"][:60]) or "(none)")
    )
    if found["B"]:
      text += "\nThese are empty or do not open:\n" + "\n".join(found["B"][:20])
    if found["S"]:
      text += "\nDocuments outside the work directory, which are not collected unless the task names that path:\n" + "\n".join(found["S"][:20])
    return text

  async def delivery_problem(self) -> str:
    """Returns what to tell the agent when its answer has no usable files behind it, or ''."""
    found = await self.delivery()
    if found is None or (found["W"] and not found["B"]):
      return ""
    if found["B"]:
      what = "These files are empty or do not open:\n" + "\n".join(found["B"][:20])
    else:
      what = f"No file in {self.session.workdir} was written or changed since the task started."
      if found["S"]:
        what += " These documents lie outside it and may not be collected:\n" + "\n".join(found["S"][:20])
    await self.session.log(f"DJO² delivery gate: {what[:300]}")
    return (
        f"Your answer is not accepted yet. {what}\n\nWrite or repair every deliverable the task asks for now, at the exact"
        " path and in the format it names, then answer again with the final summary. If the task asks for no file at all,"
        " or names a path elsewhere that you did write, repeat your complete answer."
    )

  async def delivery_warning(self, left: float) -> str:
    """Returns a note for the agent when a checkpoint has passed and nothing is delivered yet, or ''."""
    if not self.delivery_due or left > self.delivery_due[0]:
      return ""
    while self.delivery_due and left <= self.delivery_due[0]:
      self.delivery_due.pop(0)
    found = await self.delivery()
    if found is None or found["W"]:
      return ""
    await self.session.log("DJO² checkpoint: nothing delivered yet")
    return (
        f"\n[harness: no file in {self.session.workdir} has been written yet. Write a complete first version of every"
        " deliverable now, at the exact path the task names, and improve it afterwards.]"
    )

  def time_for_review(self) -> bool:
    """True if enough time remains for an independent review round and the fixes after it."""
    left = self.session.time_left()
    return left is None or left > self.finish_margin + REVIEW_MIN_SEC

  async def review(self) -> str:
    """Runs one independent review in a fresh conversation and returns its findings ('' on failure).

    The reviewer uses the same model and tools but none of the author's context; the author's conversation is
    restored afterwards. Time-boxed to REVIEW_MAX_SEC or a third of the time left beyond the wrap-up window.
    """
    saved, saved_tokens = self.messages, self.prompt_tokens
    left = self.session.time_left()
    budget = REVIEW_MAX_SEC if left is None else min(REVIEW_MAX_SEC, (left - self.finish_margin) / 3)
    start = asyncio.get_running_loop().time()
    self.messages = [
        saved[0],
        {"role": "user", "content": REVIEW_PROMPT + self.session.instruction},
    ]
    self.prompt_tokens = 0
    findings = ""
    await self.session.log(f"DJO² review {self.reviews}: independent check ({int(budget // 60)} min)")
    try:
      for _ in range(80):
        if asyncio.get_running_loop().time() - start > budget:
          self.messages.append({"role": "user", "content": "Time for the review is up. Answer now with your numbered list of defects (or NO DEFECTS)."})
          reply = await self.complete(tool_choice="none")
          findings = visible(reply.text)
          break
        reply = await self.complete()
        if reply.text or reply.calls:
          self.messages.append(reply.message())
        if not reply.calls:
          findings = visible(reply.text)
          if findings:
            break
          self.messages.append({"role": "user", "content": "Continue the review; finish with the numbered list of defects or NO DEFECTS."})
          continue
        for call in reply.calls.values():
          args = parse_arguments(call)
          result = await self.run_tool(call["name"], args) if isinstance(args, dict) else args
          self.messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
        if self.prompt_tokens > self.compact_at():
          await self.compact()
    except (OutOfTime, CutOff, openai.APIError, StreamCut) as exc:
      await self.session.log(f"DJO² review stopped: {str(exc)[:200]}")
    finally:
      self.messages, self.prompt_tokens = saved, saved_tokens
    await self.session.log(f"DJO² review {self.reviews} findings: {findings[:300]!r}")
    return findings

  def time_for_verification(self) -> bool:
    """True if enough time remains for a verification pass before the wrap-up window."""
    left = self.session.time_left()
    return left is None or left > self.finish_margin + VERIFY_MIN_SEC

  async def finish(self, why: str) -> str:
    """Prompts the model for a final summary without tools when time is up.

    Args:
      why: Reason string prepended to the wrap-up prompt.

    Returns:
      The final summary text, falling back to `self.session.final_message`.
    """
    self.messages.append({
        "role": "user",
        "content": (
            f"{why} Stop working now and answer with your final "
            "summary: what you delivered, where, and the key results."
        ),
    })
    left = self.session.time_left()
    # the summary call gets taskbridge.time_share(left, 30) seconds, and at
    # least 5
    reserve = (
        0 if left is None else left - max(5, taskbridge.time_share(left, 30))
    )
    try:
      text = visible(
          (
              await self.complete(tool_choice="none", reserve=reserve, head="")
          ).text
      )
    except (CutOff, openai.OpenAIError, OutOfTime, StreamCut):
      text = ""
    if text or self.session.final_message:
      return text or self.session.final_message
    found = await self.delivery()
    return "Delivered files:\n" + "\n".join(found["W"][:60]) if found and found["W"] else ""

  async def connect_mcp(self) -> str:
    """Connects to the task's MCP servers and registers their tools.

    Exposes a small set of MCP tools directly as OpenAI functions; for larger
    tool sets, lists their names in the system prompt and exposes `mcp_find`
    and `mcp_call`.

    Returns:
      The system-prompt section describing the available MCP tools.
    """
    for spec in self.session.mcp_servers:
      server = MCPServer(self.session, spec)
      try:
        await server.start()
      except (taskbridge.TaskError, RuntimeError, ValueError) as exc:
        await self.session.log(f"MCP server {server.name} unavailable: {exc}")
        continue
      for t in server.tools:
        name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server.name}__{t['name']}")
        self.mcp[unique_name(name, self.mcp)] = (server, t)
      await self.session.log(
          f"MCP server {server.name}: {len(server.tools)} tools"
      )
    if not self.mcp:
      return ""
    functions = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": (t.get("description") or t["name"])[:1024],
                "parameters": (
                    {
                        k: v
                        for k, v in (t.get("inputSchema") or {}).items()
                        if k != "$schema"
                    }
                    or {"type": "object", "properties": {}}
                ),
            },
        }
        for name, (_, t) in self.mcp.items()
    ]
    if (
        len(json.dumps(functions)) <= DIRECT_MCP_CHARS
        and len(self.tools) + len(functions) <= MAX_TOOLS
    ):
      self.tools += functions
      return MCP_DIRECT
    self.tools += MCP_TOOLS
    servers: dict[str, list[str]] = {}
    for name, (server, _) in self.mcp.items():
      servers.setdefault(server.name, []).append(name)
    return MCP_CATALOG.format(
        catalog="\n".join(
            f"{s}: {', '.join(names)}" for s, names in servers.items()
        )
    )

  def find_mcp(self, query: str) -> str:
    """Finds MCP tools matching `query` and formats their schemas.

    Returns as many matching tool schemas as fit within `TOOL_RESULT_CHARS`
    (always at least one, without truncating any individual schema).

    Args:
      query: Tool name or search keywords.

    Returns:
      Formatted descriptions and JSON parameter schemas of matching tools.
    """
    words = [w for w in re.split(r"[^a-z0-9]+", query.lower()) if w]

    def score(item):
      name, (_, t) = item
      text = f"{name} {t.get('description') or ''}".lower()
      return (
          (query == name) * 100
          + sum(w in name.lower() for w in words) * 3
          + sum(w in text for w in words)
      )

    best = [
        item
        for item in sorted(self.mcp.items(), key=score, reverse=True)[:8]
        if score(item) > 0
    ]
    if not best:
      return (
          f"no tool matches {query!r}; the names are listed in the system"
          " prompt"
      )
    found = [
        f"{name}: {(t.get('description') or '')[:400]}\nparameters:"
        f" {json.dumps(t.get('inputSchema') or {})}"
        for name, (_, t) in best
    ]
    while len(found) > 1 and len("\n\n".join(found)) > TOOL_RESULT_CHARS:
      found.pop()
    return "\n\n".join(found)

  async def complete(
      self,
      tool_choice: str = "auto",
      reserve: float | None = None,
      head: str | None = None,
  ) -> Reply:
    """Streams one model completion with retries and context-limit recovery.

    Stops streaming `reserve` seconds before the task deadline. Automatically
    adapts token limit parameters, shrinks output ceilings, or compacts the
    conversation when the endpoint reports a context-length error.

    Args:
      tool_choice: OpenAI `tool_choice` value (`"auto"` or `"none"`).
      reserve: Seconds before the task deadline at which to cut off the call.
      head: Prefix text from a prior length-truncated reply, if continuing.

    Returns:
      The completed `Reply` object.

    Raises:
      OutOfTime: If a transient error occurs and there is not enough time left
        to wait and retry.
      CutOff: If the response is still streaming when `reserve` is reached.
      openai.APIError: If a non-retryable API error occurs or retries are
        exhausted.
      StreamCut: If every stream, retries included, ends without a finish
        reason.
    """
    reserve = self.finish_margin if reserve is None else reserve
    waits = iter(RETRY_WAITS)
    tries = 0
    while True:
      try:
        reply = await self.stream(self.messages, tool_choice, reserve, head)
        if reply.finish is None:
          raise StreamCut("the stream ended without a finish reason")
        await self.record(reply)
        return reply
      except openai.APIStatusError as exc:
        if exc.status_code == 400 and await self.remedy(str(exc)):
          continue
        # DJO²: an upstream that refuses one call (402/403/404 from a gateway in front of several hosts) may
        # answer the next one; retry it like a transient error instead of ending the task
        if not (exc.status_code in (402, 403, 404, 408, 409, 429) or exc.status_code >= 500):
          raise
        failure = exc
      except StreamBadRequest as exc:
        if await self.remedy(str(exc)):
          continue
        raise
      # a connection error, a timeout, or a stream that errored or ended early
      except (openai.APIError, StreamCut) as exc:
        failure = exc
      # DJO²: stay patient while the task still has time. A busy model endpoint usually recovers within minutes;
      # giving up early throws away hours of work. After the listed waits, retry every 180 s, up to 40 tries.
      tries += 1
      wait = next(waits, None)
      if wait is None:
        if tries > 40 and self.session.time_left() is None:
          raise failure  # with a deadline, OutOfTime below ends the waiting
        wait = 180
      left = self.session.time_left()
      if left is not None and left - wait < reserve:
        await self.session.log(
            f"model call failed ({str(failure)[:300]}); no time left to wait"
            f" {wait}s"
        )
        raise OutOfTime(str(failure)[:300]) from failure
      await self.session.log(
          f"model call failed ({str(failure)[:300]}); again in {wait}s"
      )
      await asyncio.sleep(wait)

  async def remedy(self, error: str) -> bool:
    """Adjusts request parameters for the next call after a bad request.

    Args:
      error: The error message returned by a 400 response or stream failure.

    Returns:
      True if the request parameters were adjusted and the call can be retried.
    """
    if CONTEXT_FULL.search(error):
      # The conversation does not fit. Try in this order:
      # 1. fewer output tokens, when the error shows that alone makes room
      #    (restored as the prompt shrinks);
      # 2. compact() what the model has already read;
      # 3. fewer output tokens anyway, when the error did not give the
      #    prompt's size;
      # 4. cut_unread(), the tool results the model has not read yet.
      sent, measured = self.max_output, self.learn_context(error)
      if (
          measured
          and self.room() >= MIN_OUTPUT
          and self.output_limit() < sent
      ):
        return True
      return bool(
          await self.compact(force=True)
          or (not measured and self.output_limit() < sent)
          or self.cut_unread()
      )
    return (
        self.use_responses(error)
        or self.use_max_tokens(error)
        or self.drop_effort(error)
        or self.shrink_output(error)
    )

  def use_responses(self, error: str) -> bool:
    """Switches to the Responses API if a Chat Completions 400 points there.

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if calls now go to the Responses API.
    """
    if self.responses or not RESPONSES_ONLY.search(error):
      return False
    self.responses = True
    return True

  def use_max_tokens(self, error: str) -> bool:
    """Switches to `max_tokens` if `error` rejects `max_completion_tokens`.

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if the token limit parameter was switched to `max_tokens`.
    """
    if (
        self.token_limit != "max_completion_tokens"
        or "max_completion_tokens" not in error
        or not UNSUPPORTED.search(error)
    ):
      return False
    self.token_limit = "max_tokens"
    return True

  def drop_effort(self, error: str) -> bool:
    """Stops sending `reasoning_effort` once an endpoint refuses it.

    A model without reasoning, or a server that does not know the parameter,
    answers `400` naming it (`reasoning.effort` on the Responses API).

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if `reasoning_effort` was being sent and is now dropped.
    """
    if not self.effort or not re.search(r"reasoning[._]effort", error):
      return False
    self.effort = {}
    return True

  def shrink_output(self, error: str) -> bool:
    """Lowers `output_ceiling` when `error` indicates a smaller output limit.

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if `output_ceiling` was reduced, else `False`.
    """
    if UNSUPPORTED.search(error):
      return False
    limit = re.search(r"(\d+)\s*\(exclusive\)", error)
    stated = re.search(
        r"at most (\d+)|(\d+), which is the maximum|maximum (?:allowed"
        r" )?(?:number of )?(?:output|"
        r"completion) tokens (?:is |of )?(\d+)",
        error,
        re.I,
    )
    if limit:
      new = int(limit.group(1)) - 1
    elif stated:
      new = int(next(g for g in stated.groups() if g))
    elif re.search(
        r"max_?(completion_)?tokens|maxOutputTokens|output tokens", error, re.I
    ):
      new = self.max_output // 2
    else:
      return False
    if new >= self.max_output or new < MIN_OUTPUT:
      return False
    self.output_ceiling = new
    return True

  def learn_context(self, error: str) -> bool:
    """Extracts context window and prompt token counts from `error`.

    Args:
      error: Error message string from a context-length `APIStatusError`.

    Returns:
      `True` if both `context_window` and `prompt_tokens` are now known.
    """
    window, prompt = WINDOW_RE.search(error), PROMPT_RE.search(error)
    if window:
      self.context_window = int(next(g for g in window.groups() if g))
    if prompt:
      self.prompt_tokens = int(next(g for g in prompt.groups() if g))
    return bool(prompt and self.context_window)

  def room(self) -> int | None:
    """Returns remaining output token capacity in the known context window.

    Returns:
      Available tokens beside the prompt, or `None` if the window size is
      unknown.
    """
    return (
        self.context_window - self.prompt_tokens - CONTEXT_MARGIN
        if self.context_window
        else None
    )

  def output_limit(self) -> int:
    """Computes the max output tokens to request on the next completion call.

    Returns:
      `output_ceiling`, clamped down to `room()` when known (never below
      `MIN_OUTPUT`).
    """
    room = self.room()
    return (
        self.output_ceiling
        if room is None
        else max(MIN_OUTPUT, min(self.output_ceiling, room))
    )

  def compact_at(self) -> int:
    """Returns the prompt token threshold at which to trigger compaction.

    Returns:
      `COMPACT_AT_TOKENS`, or a lower threshold when the known context window
      requires more room for output.
    """
    if not self.context_window:
      return COMPACT_AT_TOKENS
    room = min(self.output_ceiling, self.context_window // 2)
    return max(
        self.context_window // 4,
        min(COMPACT_AT_TOKENS, self.context_window - room - CONTEXT_MARGIN),
    )

  def estimate_prompt_tokens(self) -> int:
    """Estimates prompt token count at four JSON characters per token.

    Skips `output_items`, which repeat a Responses API turn's text and calls
    plus encrypted reasoning whose length does not track its token count.

    Returns:
      Estimated number of tokens in `self.messages`.
    """
    return (
        sum(
            len(json.dumps({k: v for k, v in m.items() if k != "output_items"}))
            for m in self.messages
        )
        // 4
    )

  async def stream(
      self,
      messages: list[dict[str, Any]],
      tool_choice: str,
      reserve: float,
      head: str | None = None,
  ) -> Reply:
    """Streams a single chat completion call up to `reserve` seconds before end.

    If `head` is provided and the stream is cut off or cancelled, updates
    `self.session.final_message` with `visible(head + reply.text)`.

    Args:
      messages: Conversation message list to send.
      tool_choice: OpenAI `tool_choice` setting (`"auto"` or `"none"`).
      reserve: Seconds to hold back before the session deadline.
      head: Prefix text from an earlier truncated response, or `None`.

    Returns:
      The accumulated `Reply` instance.

    Raises:
      CutOff: If the stream times out at `left - reserve`.
      asyncio.CancelledError: If the task is cancelled during streaming.
    """
    left = self.session.time_left()
    self.max_output = self.output_limit()
    reply = Reply()

    async def read():
      if self.responses:
        await self.respond(reply, messages, tool_choice)
        return
      stream = await client.chat.completions.create(
          model=MODEL,
          messages=marked(messages),
          tools=self.tools,
          tool_choice=tool_choice,
          stream=True,
          stream_options={"include_usage": True},
          **self.effort,
          **{self.token_limit: self.max_output},
      )
      async for chunk in stream:
        reply.usage = chunk.usage or reply.usage
        if not chunk.choices:
          continue
        delta = chunk.choices[0].delta
        reply.finish = chunk.choices[0].finish_reason or reply.finish
        reply.text += delta.content or ""
        reply.reasoning += (
            getattr(delta, "reasoning_content", None)
            or getattr(delta, "reasoning", None)
            or ""
        )
        reply.extra = merged(reply.extra, extra_fields(delta, DELTA_FIELDS))
        for part in delta.tool_calls or []:
          reply.add_call(part)

    try:
      await asyncio.wait_for(read(), None if left is None else left - reserve)
    except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
      if head is not None:
        self.session.final_message = (
            visible(head + reply.text) or self.session.final_message
        )
      if isinstance(exc, asyncio.CancelledError):
        raise
      raise CutOff() from None
    except openai.APIError as exc:
      # the SDK raises an error sent inside a chat stream as an APIError
      said = {
          "message": getattr(exc, "message", None) or str(exc),
          "type": getattr(exc, "type", None),
          "code": getattr(exc, "code", None),
      }
      if isinstance(exc, openai.APIStatusError) or isinstance(
          stream_error(said), StreamCut
      ):
        raise
      raise StreamBadRequest(said["message"]) from exc
    for n, call in reply.calls.items():
      call["id"] = call["id"] or f"call_{n}_{len(self.messages)}"
      # some open models leak chat-template tokens into it
      call["name"] = call["name"].split("<|")[0].strip()
    return reply

  async def respond(
      self, reply: Reply, messages: list[dict[str, Any]], tool_choice: str
  ) -> None:
    """Streams a single Responses API call into `reply`.

    Keeps the conversation in Chat Completions format and converts it on each
    call via `response_input`. Because `store=False`, each response's output
    items (including encrypted reasoning) are saved and echoed back on
    subsequent turns. If the stream ends before `response.completed` or
    `response.incomplete`, `reply.finish` remains `None` so the call is retried.

    Args:
      reply: The `Reply` to populate as events arrive.
      messages: Conversation message list to send.
      tool_choice: `"auto"` or `"none"`.

    Raises:
      StreamCut: If the stream reports a transient error.
      StreamBadRequest: If the stream reports a non-retryable bad request.
    """
    effort = self.effort.get("reasoning_effort")
    stream = await client.responses.create(
        model=MODEL,
        input=response_input(messages),
        tools=[
            {"type": "function", **t["function"], "strict": False}
            for t in self.tools
        ],
        tool_choice=tool_choice,
        stream=True,
        store=False,
        include=["reasoning.encrypted_content"],
        max_output_tokens=self.max_output,
        **({"reasoning": {"effort": effort}} if effort else {}),
    )
    async for event in stream:
      kind = getattr(event, "type", "")
      if kind == "response.output_text.delta":
        reply.text += event.delta or ""
      elif kind in ("error", "response.failed"):
        raise stream_error(
            getattr(getattr(event, "response", None), "error", None) or event
        )
      elif kind in ("response.completed", "response.incomplete"):
        done = event.response
        items = [i.model_dump(exclude_none=True) for i in done.output or []]
        reply.extra = {"output_items": items}
        reply.text = "".join(
            part.get("text", "")
            for item in items
            if item.get("type") == "message"
            for part in item.get("content") or []
            if part.get("type") == "output_text"
        )
        for item in items:
          if item.get("type") == "function_call":
            reply.calls[len(reply.calls)] = {
                "id": item.get("call_id") or "",
                "name": item.get("name") or "",
                "arguments": item.get("arguments") or "",
                "extra": {},
                "function_extra": {},
            }
        reply.usage = chat_usage(done.usage)
        reason = getattr(done.incomplete_details, "reason", None)
        if kind == "response.completed":
          reply.finish = "tool_calls" if reply.calls else "stop"
        else:
          reply.finish = reason if reason == "content_filter" else "length"

  async def record(self, reply: Reply) -> None:
    """Updates `prompt_tokens` from `reply` and reports token usage.

    Args:
      reply: Completed `Reply` from `stream()`.
    """
    if reply.usage is None:
      self.prompt_tokens = self.estimate_prompt_tokens()
      return
    self.prompt_tokens = reply.usage.prompt_tokens or 0
    await self.report(reply)

  async def report(self, reply: Reply) -> None:
    """Reports token usage from `reply` to the evaluator session if present.

    Args:
      reply: Completed `Reply` whose `usage` should be reported.
    """
    usage = reply.usage
    if usage is None:
      return
    cached = (
        getattr(
            getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0
        )
        or 0
    )
    await self.session.usage(
        MODEL, usage.prompt_tokens or 0, usage.completion_tokens or 0, cached
    )

  async def run_tool(self, name: str, args: dict[str, Any]) -> str:
    """Dispatches a tool call by `name` and returns its clipped text output.

    Args:
      name: Tool function name (`bash`, `read_file`, `write_file`, `edit_file`,
        `mcp_find`, `mcp_call`, or a direct MCP tool name).
      args: Parsed tool arguments dictionary.

    Returns:
      The tool output or error string.
    """
    await self.session.log(f"{name} {json.dumps(args)[:400]}")
    try:
      if name == "mcp_call":
        name, args = str(args.get("tool", "")), args.get("arguments") or {}
        args = json.loads(args) if isinstance(args, str) else args
        if name not in self.mcp:
          return f"error: no tool named {name!r}; use mcp_find"
      if name in self.mcp:
        server, t = self.mcp[name]
        return clip(await server.call(t["name"], args))
      if name == "mcp_find":
        return self.find_mcp(str(args.get("query", "")))
      handler = {
          "bash": self.bash,
          "read_file": self.read_file,
          "write_file": self.write_file,
          "edit_file": self.edit_file,
      }.get(name)
      return (
          clip(await handler(**args))
          if handler
          else f"error: there is no tool named {name}"
      )
    except taskbridge.TaskError as exc:
      return f"error: {exc}"
    except (
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
    ) as exc:
      return f"error: {type(exc).__name__}: {exc}"

  def path(self, path: str) -> str:
    """Resolves `path` relative to `self.session.workdir` if not absolute.

    Args:
      path: Absolute or workdir-relative file path.

    Returns:
      The resolved container path string.
    """
    return (
        path
        if path.startswith("/")
        else posixpath.join(self.session.workdir, path)
    )

  async def bash(self, command: str, timeout_sec: int = 120) -> str:
    """Executes `command` with bash in the task container.

    Args:
      command: Shell command string to run.
      timeout_sec: Timeout in seconds, cut to end before the time kept for the
        final summary.

    Returns:
      Formatted exit code and command output string.
    """
    cap = int(self.session.limits.get("exec_timeout_sec") or 600)
    left = self.session.time_left()
    if left is not None:
      cap = min(cap, max(1, int(left - self.finish_margin)))
    result = await self.session.exec(
        command, taskbridge.positive_int(timeout_sec, 120, cap)
    )
    note = " (timed out)" if result.get("timed_out") else ""
    return (
        "exit code"
        f" {result['exit_code']}{note}\n{result['output'] or '(no output)'}"
    )

  async def read_file(self, path: str) -> str:
    """Reads a UTF-8 text file from `path` in the task container.

    Args:
      path: File path inside the task container.

    Returns:
      Decoded file contents, or a notice if the file is binary or empty.
    """
    data = await self.session.read_file(self.path(path))
    if b"\0" in data[:8192]:
      return (
          f"{path} is a binary file ({len(data)} bytes); inspect it with bash"
          " (python3, unzip -l, ...)"
      )
    return data.decode("utf-8", "replace") or "(empty file)"

  async def write_file(
      self, path: str, content: str, append: bool = False
  ) -> str:
    """Writes or appends `content` to `path` in the task container.

    Args:
      path: Destination file path inside the task container.
      content: Text content to write.
      append: Whether to append to the file instead of overwriting.

    Returns:
      Confirmation string with the resulting file size in bytes.
    """
    size = await self.session.write_file(
        self.path(path), content, append=bool(append)
    )
    return f"{path} now holds {size} bytes"

  async def edit_file(
      self, path: str, old_text: str, new_text: str, replace_all: bool = False
  ) -> str:
    """Replaces `old_text` with `new_text` in `path` inside the task container.

    Args:
      path: Target file path inside the task container.
      old_text: Substring to search for.
      new_text: Replacement string.
      replace_all: Whether to replace all occurrences instead of requiring one.

    Returns:
      Confirmation string or an error message if `old_text` is missing or
      ambiguous.
    """
    text = (await self.session.read_file(self.path(path))).decode("utf-8")
    count = text.count(old_text) if old_text else 0
    if count == 0:
      return f"error: old_text was not found in {path}"
    if count > 1 and not replace_all:
      return (
          f"error: old_text occurs {count} times in {path}; add context to make"
          " it unique, or set replace_all"
      )
    await self.session.write_file(
        self.path(path),
        text.replace(old_text, new_text, -1 if replace_all else 1),
    )
    return f"replaced {count if replace_all else 1} occurrence(s) in {path}"

  def unread(self) -> list[dict[str, Any]]:
    """Returns tool result messages appended after the last assistant turn.

    Returns:
      List of unread `"tool"` role message dictionaries.
    """
    last = max(
        (n for n, m in enumerate(self.messages) if m["role"] == "assistant"),
        default=0,
    )
    return [m for m in self.messages[last:] if m["role"] == "tool"]

  async def compact(self, force: bool = False) -> bool:
    """Compacts conversation history without modifying unread tool results.

    First truncates older read tool outputs (keeping `KEEP_RECENT_RESULTS`
    unless `force` is `True`). If that is insufficient, summarizes older turns
    via a model call. Claude's thinking blocks stay on the kept turns: a block's
    signature does not depend on the turns before it, and Claude refuses a tool
    loop whose newest turn lost its block.

    Args:
      force: Whether compaction was triggered by a context-full error.

    Returns:
      `True` if any tool results were truncated or turns were summarized.
    """
    unread = {id(m) for m in self.unread()}
    results = [
        (n, m) for n, m in enumerate(self.messages) if m["role"] == "tool"
    ]
    # with `force`, the endpoint's own count of the prompt wins when it is
    # larger: the estimate can run low
    cuts, size = [], max(
        self.estimate_prompt_tokens(), self.prompt_tokens if force else 0
    )
    for n, m in results if force else results[:-KEEP_RECENT_RESULTS]:
      if force and self.context_window and size <= self.compact_at():
        break
      if len(m["content"]) > 600 and id(m) not in unread:
        size -= (len(m["content"]) - 400) // 4
        m["content"] = (
            m["content"][:400]
            + "\n[... removed to save context; run the tool again if needed"
            " ...]"
        )
        cuts.append(n)
    if cuts:
      await self.session.log(f"context: cut {len(cuts)} old tool results")
      self.prompt_tokens = self.estimate_prompt_tokens()
      if (
          not force
          or not self.context_window
          or self.prompt_tokens <= self.compact_at()
      ):
        return True
    cut = len(self.messages) - 6
    # the kept turns must not start with tool results whose call was replaced by
    # the notes
    while cut > 3 and self.messages[cut]["role"] == "tool":
      cut -= 1
    if cut < 10:  # too few turns to be worth a notes call
      return bool(cuts)
    try:
      notes = await self.stream(
          self.messages[:cut] + [{"role": "user", "content": SUMMARY_PROMPT}],
          "none",
          self.finish_margin,
      )
    except (openai.APIError, StreamCut, asyncio.TimeoutError) as exc:
      await self.session.log(
          f"context: notes failed ({str(exc)[:200] or 'out of time'})"
      )
      return bool(cuts)
    await self.report(notes)
    if notes.finish is None:
      await self.session.log(
          "context: the notes were cut short, so the turns are kept"
      )
      return bool(cuts)
    text = visible(notes.text)
    if not text:
      await self.session.log(
          "context: the notes came back empty, so the turns are kept"
      )
      return bool(cuts)
    if notes.finish == "length":
      text += "\n[the notes were cut off at the output limit]"
    self.messages = (
        self.messages[:2]
        + [{
            "role": "user",
            "content": (
                "Your notes on the work so far (earlier "
                "turns were removed to save context):\n"
                + text
            ),
        }]
        + self.messages[cut:]
    )
    await self.session.log(f"context: replaced {cut - 2} messages with notes")
    self.prompt_tokens = self.estimate_prompt_tokens()
    return True

  def cut_unread(self) -> bool:
    """Truncates unread tool results as a last resort when context is full.

    Clips each unread tool output exceeding `2 * UNREAD_KEEP` to an equal share
    of the remaining context window (or halves it when the window size is
    unknown).

    Returns:
      `True` if at least one unread tool result was shortened, else `False`.
    """
    unread = [m for m in self.unread() if len(m["content"]) > 2 * UNREAD_KEEP]
    if not unread:
      return False
    share = None
    if self.context_window:
      rest = (
          self.estimate_prompt_tokens()
          - sum(len(m["content"]) for m in unread) // 4
      )
      share = (self.compact_at() - rest) * 4 // len(unread)
    for m in unread:
      size = len(m["content"])
      # a share within 100 characters of the size would barely shrink it
      keep = size // 2 if share is None or share >= size - 100 else share
      m["content"] = clip(m["content"], max(UNREAD_KEEP, keep))
    self.prompt_tokens = self.estimate_prompt_tokens()
    return True


async def solve(session: taskbridge.Session) -> str:
  """Runs `Agent` on `session` and returns the final answer.

  Args:
    session: Active task session.

  Returns:
    The final summary string returned by the agent.
  """
  print(
      f"task: workdir {session.workdir}, model {MODEL},"
      f" {len(session.mcp_servers)} MCP server(s)",
      file=sys.stderr,
  )
  return await Agent(session).run()


if __name__ == "__main__":
  taskbridge.run(solve)
