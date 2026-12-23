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
import shlex
import base64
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
# DJO²: sponsored models that take images get view_image; text-only ones (gpt-oss, GLM) work from OCR.
# DJO2_VISION=0/1 overrides the choice.
VISION = os.environ.get("DJO2_VISION", "").strip() or (
    "1" if any(m in MODEL.lower() for m in ("gemini", "claude", "gemma", "llama-4")) else "0"
)
VISION = VISION == "1"
MAX_IMAGE_BYTES = 5 << 20  # one image sent to the model
KEEP_IMAGES = 8  # newest images kept when the conversation is compacted
IMAGE_TOKENS = 1600  # rough prompt size of one image, for the estimate
IMAGE_REFUSED = re.compile(r"image|multimodal|vision|content.{0,40}(must be a string|type)", re.I)
COMPACT_AT_TOKENS = int(os.environ.get("COMPACT_AT_TOKENS", "150000"))
# DJO²: minimum time (seconds) beyond the wrap-up window needed to run the verification pass
VERIFY_MIN_SEC = int(os.environ.get("DJO2_VERIFY_MIN_SEC", "600"))
# DJO²: independent review rounds after the answer, while plenty of time is left (team of roles, one model)
REVIEWS = int(os.environ.get("DJO2_REVIEWS", "2"))
REVIEW_MIN_SEC = int(os.environ.get("DJO2_REVIEW_MIN_SEC", "1800"))
REVIEW_MAX_SEC = int(os.environ.get("DJO2_REVIEW_MAX_SEC", "2400"))
REVIEW_PROMPT = """You are the independent checking engineer (DJO² review). Another engineer produced the deliverables for the task below; you have not seen their work or reasoning. Check it as a licensed reviewer would, using your tools: read the task and every file it provides that matters, the requirements ledger at /tmp/djo2_ledger.md if it exists, and every deliverable. Check: each deliverable exists at the exact path, in the requested format, opens with a standard reader and passes any schema or validator; every hard constraint holds, re-computed independently with code; the numbers are right and consistent across files; nothing the task asks for is missing. Do NOT change any deliverable – only read and compute (scratch files go under /tmp). Finish with a numbered list of concrete defects, each with file, location and the correct value or fix, most severe first. If you find no defect that matters, answer exactly: NO DEFECTS.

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
# DJO²: the reviewer's all-clear, only when the answer starts with it ("1. The memo claims NO DEFECTS, but ..." is a finding)
NO_DEFECTS = re.compile(r"\W*(?:there are |i found )?no defects\b(?!\W*(?:in|except|but|other)\b)", re.I)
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
    timeout=1740,  # DJO²: xhigh reasoning can stay silent for many minutes; the egress proxy cuts idle connections at 1800 s
)

SYSTEM = """You are an expert engineer working on a task in a Linux container. Your tools act inside it: bash (it \
starts in {workdir}), read_file, write_file and edit_file. The container has no internet access.{mcp}

How to work (DJO² ledger-first method):
- Read the whole task, then look at the files you were given before choosing an approach. Open every document and drawing the task mentions; read_file returns the text of pdf and office files.
- Before any design work and before you write any deliverable, write a requirements ledger to /tmp/djo2_ledger.md (outside the work directory, it is not a deliverable): every deliverable (exact path, file name, format), every explicit constraint, which of them are HARD constraints (safety, code compliance, feasibility, physical limits), the design objective (e.g. minimise cost, weight or material), the units and the governing codes or standards the task names. Update the ledger as you learn.
- Grading logic you must respect: a deliverable that breaks any hard constraint loses most of its credit, however good the rest is. So first make every hard constraint hold with a clear, documented margin; only then optimise the objective as far as the constraints allow instead of stopping at a merely compliant design.
- Work in small, verified steps. Compute numbers with code rather than by hand, keep units explicit in every calculation, and cross-check each key result with an independent method or a limiting case.
- State assumptions explicitly in the deliverable when the task leaves something open, and choose the conservative option for safety-relevant values.
- When the task says how the result is checked (a time limit, a format, a test), check it that way yourself.
- Write each deliverable exactly where, under the name and in the format the task asks for. Write it early, then \
improve it.
{images}- Produce office and binary formats (docx, xlsx, pdf, ...) with code, such as python3 and the libraries in the \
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

IMAGES_TEXT_ONLY = """- You cannot see images. For a drawing or scan among the inputs (png, jpg, tif, pdf), extract its content with the \
tools listed in "Container tools" in the task message: OCR (tesseract, pytesseract, easyocr), pdftotext/pdfimages, \
or image analysis in python (PIL, numpy, opencv: size, scale bar, line and grid detection, colour legends). Record \
what you read and what you had to assume in the ledger and in the deliverable; never ignore a drawing silently.
"""

IMAGES_VISION = """- Drawings, scans and photos: look at them with view_image before you decide anything that depends on them. \
View the whole sheet first, then zoom into title blocks, legends, schedules, dimensions and callouts with crop until \
the text is sharp; for a pdf, view each relevant page. Cross-check every dimension or tag you take from an image \
against a second source (OCR, pdftotext, a schedule, the scale bar) and record it in the ledger. Also render your own \
drawings, documents and plots to an image and look at them before you finish.
"""

MCP_DIRECT = """

The task also offers its own tools (the functions named <server>__<tool>)."""

MCP_CATALOG = """

The task also offers its own tools, listed below by server. Call mcp_find to see a tool's parameters, then mcp_call \
to run it.
{catalog}"""

VERIFY_PROMPT = """Before this answer is accepted, run one verification pass (DJO² gate). Read /tmp/djo2_ledger.md and, for every line, check the actual files: does each deliverable exist at the exact path, in the requested format, open without errors and pass its schema or validator (run it)? Is every hard constraint met with margin, re-computed with code from the final values in the deliverable (not from memory)? Are units, totals and references consistent across all files? Fix anything that fails, using your tools. Then answer again with the final summary of the deliverables and key results."""

# DJO² delivery gate: before an answer is final, the harness itself checks that the agent wrote something in the work
# directory. A summary or an apology without any written file scores 0 (dev run 51101613743: "I'm sorry, but I'm not able
# to provide ..." after two reviews named the untouched stub). Sent back at most DELIVERY_NUDGES times, while time is left.
DELIVERY_NUDGES = int(os.environ.get("DJO2_DELIVERY_NUDGES", "2"))
# DJO²: the delivery gate also runs in the last minutes before the wrap-up window, where verification no longer fits: an
# apology without any file scores 0, a minimal file written in two minutes earns partial credit.
DELIVERY_MIN_SEC = int(os.environ.get("DJO2_DELIVERY_MIN_SEC", "120"))
EMPTY_TURNS = 5  # consecutive empty turns that end a run while plenty of time is left; 2 when it is short
DELIVERY_MARK = "/tmp/.djo2_start"
DELIVERY_PROMPT = """The task is not done: no file in the work directory has been created or changed since you started{extra}, so \
nothing can be graded and the score would be 0. Do not apologise and do not stop. Produce a minimal but valid version of \
every required deliverable now, at the exact path and in the requested format (replace any stub completely), run it or \
open it to prove it works, then improve it in the time left. Answer with the summary only after the files exist."""


# DJO² named files: most tasks grade files whose names stand in the task text (often one archive). Before an answer is final, the harness
# looks for every name itself: in the work directory, in the folders the task names and inside archives. A name that exists nowhere is
# reported once; the model creates the file or says why none is needed. Halfway and at 80 % of the time the agent hears what is still missing.
NAMED_FILE = re.compile(
    r"(?<![\w./:@*<>{}-])((?:/|\./)?(?:[\w-]+/)*[\w-][\w.-]*\.(?:zip|docx|xlsx|xlsm|pptx|pdf|csv|json|md|txt|ifc|dxf|dwg|py|png|svg|html|ya?ml|xml|inp|step|stl))(?![\w/*<>{}-])",
    re.I)
MAX_NAMED = 40
NAMED_PROMPT = """The task text names these files, but no file of that name exists in the work directory, in the folders the task names or inside \
an archive there: {missing}. Read the task again for each one. If it is a deliverable, or belongs into one (an archive, for example), create \
it now under exactly that name and path and check that it opens. If it is only an example or optional, say so in one line of your final \
answer. Then answer again with the summary."""
NAMED_SCRIPT = r"""
roots="$1"; shift
inside=$(find $roots -xdev -type f -name '*.zip' -size -200M 2>/dev/null | head -20 | while read -r z; do unzip -Z1 "$z" 2>/dev/null || python3 -m zipfile -l "$z" 2>/dev/null | awk 'NR>1{print $1}'; done | sed 's|.*/||')
for n in "$@"; do
  [ -n "$(find $roots -xdev \( -name node_modules -o -name .git \) -prune -o -iname "$n" -print -quit 2>/dev/null)" ] && continue
  printf '%s\n' "$inside" | grep -qixF -- "$n" && continue
  printf 'MISSING %s\n' "$n"
done; echo CHECKED
"""
REMIND_AT = (0.5, 0.8)  # share of the time used

# DJO² reading documents: in our own dev run of a validation memo the agent read two pdf reports with `sed` and `strings`, saw binary noise,
# wrote the memo anyway and never opened the drawing the task asked for. So read_file returns the text of office and pdf files, a shell command
# that prints such a file raw gets a hint, and before the verification pass the harness lists the input documents the agent never opened.
DOCUMENT = re.compile(r"\.(?:pdf|docx|xlsx|xlsm|pptx)$", re.I)
RAW_READ = re.compile(r"(?:^|[|;&]\s*)(?:cat|sed|head|tail|less|more|strings|awk|grep)\b[^|;&]*\.(?:pdf|docx|xlsx|xlsm|pptx)\b", re.I)
RAW_HINT = "\n[note: this file is a binary document, so raw text tools show noise or nothing. read_file returns its text; for a drawing or scan look at the page itself.]"
EXTRACT_SCRIPT = r"""
import sys, subprocess
p = sys.argv[1]; low = p.lower()
def say(*a): print(*a)
if low.endswith(".pdf"):
    try:
        r = subprocess.run(["pdftotext", "-layout", p, "-"], capture_output=True, text=True, errors="replace"); t = r.stdout
        if r.returncode and not t.strip(): sys.exit(1)
        pages = t.split("\f")[:-1] or [t]
    except FileNotFoundError:
        try:
            import fitz; pages = [g.get_text() for g in fitz.open(p)]
        except ImportError:
            from pypdf import PdfReader; pages = [g.extract_text() or "" for g in PdfReader(p).pages]
    for n, t in enumerate(pages, 1):
        say("--- page %d of %d%s" % (n, len(pages), "" if t.strip() else " (no text: a drawing or scan)")); say(t.rstrip())
elif low.endswith(".docx"):
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    d = docx.Document(p)
    for el in d.element.body.iterchildren():
        if el.tag.endswith("}p"): say(Paragraph(el, d).text)
        elif el.tag.endswith("}tbl"):
            for r in Table(el, d).rows: say(" | ".join(c.text.replace("\n", " ") for c in r.cells))
elif low.endswith((".xlsx", ".xlsm")):
    import openpyxl
    f, v = openpyxl.load_workbook(p), openpyxl.load_workbook(p, data_only=True)
    for w in f.worksheets:
        say("--- sheet %s %s" % (w.title, w.dimensions))
        for row in w.iter_rows():
            for c in row:
                if c.value is not None:
                    x = v[w.title][c.coordinate].value
                    say("%s: %s%s" % (c.coordinate, c.value, " = %s" % x if x != c.value else ""))
else:
    from pptx import Presentation
    for n, sl in enumerate(Presentation(p).slides, 1):
        say("--- slide %d" % n)
        for sh in sl.shapes:
            if sh.has_text_frame: say(sh.text_frame.text)
"""
INPUT_KINDS = ("pdf", "docx", "xlsx", "xlsm", "pptx", "csv", "png", "jpg", "jpeg", "tif", "tiff", "dwg", "dxf", "ifc", "txt", "md", "json")
MAX_UNOPENED = 30
UNOPENED_NOTE = """

The harness also checked which input documents you opened. You never opened these: {files}. Open each one that could bear on the task (a drawing \
with view_image, a document with read_file), check your deliverables against it, and correct them. Name the ones that do not matter."""


# DJO²: what the task container offers, measured once at the start and given to the model with the task, so it uses
# real tools (OCR, IFC, solvers) instead of guessing whether they exist. Read-only, 30 s cap, failure is silent.
INVENTORY_SCRIPT = r"""
for c in python3 tesseract pdftotext pdfimages libreoffice soffice convert gs ffmpeg node java gcc; do command -v $c >/dev/null 2>&1 && printf '%s ' "$c"; done
command -v python3 >/dev/null 2>&1 && python3 - <<'PY' 2>/dev/null
import importlib.util as u
mods = ["numpy","scipy","pandas","sympy","pint","matplotlib","PIL","cv2","pytesseract","easyocr","ifcopenshell","ezdxf",
        "docx","openpyxl","reportlab","fitz","pdfplumber","networkx","ortools","pulp","cvxpy","shapely","jsonschema","CoolProp","fluids","ht"]
print(" ".join(m for m in mods if u.find_spec(m)))
PY
"""


# DJO²: text-only models cannot read drawings. When the container has tesseract, the harness reads the input images once,
# before the model starts, into /tmp/djo2_drawings.txt (outside the work directory, not a deliverable) and tells the model.
# Run 51142430460: told only how to do it, gpt-oss-20b answered that the task "can only be derived from the seven PNG drawing sheets".
OCR_SCRIPT = r"""
command -v tesseract >/dev/null 2>&1 || exit 0
out=/tmp/djo2_drawings.txt; : > "$out"; SECONDS=0
find . -xdev \( -name .git -o -name output -o -name node_modules \) -prune -o -type f \( -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.tif' -o -iname '*.tiff' \) -print 2>/dev/null | sort | head -16 | while read -r f; do
  [ "$SECONDS" -lt "${DJO2_OCR_SEC:-390}" ] || break
  printf '===== %s =====\n' "$f" >> "$out"
  timeout 25 tesseract "$f" - --psm 11 2>/dev/null | tr -s ' \n' | head -c 6000 >> "$out"; printf '\n' >> "$out"
done
printf 'images=%s chars=%s\n' "$(grep -c '^===== ' "$out")" "$(wc -c < "$out")"
"""


# DJO² keep-working: commands that run one python script and nothing else (python3 output/solution.py ...).
KEEP_RUN = re.compile(r"^(?:cd (?P<dir>[\w./-]+) && )?python3? (?P<script>[\w./-]+\.py)(?: [^;&|<>`$\n]*)?$")
KEEP_DIR = "/tmp/djo2_last_good"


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
        "Read a file from the task container as text. Also returns the text of"
        " pdf (by page), docx, xlsx (cells with formula and value) and pptx"
        " files.",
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
VIEW_TOOL = tool(
    "view_image",
    "Look at an image (png, jpg, gif, webp, tif, bmp) or one page of a pdf in"
    " the task container. Large sheets are scaled down: pass crop to zoom into"
    " a region at full resolution.",
    ["path"],
    path={"type": "string"},
    page={"type": "integer", "description": "Page of a pdf or multi-page tif, from 1 (default 1)."},
    crop={
        "type": "array",
        "items": {"type": "number"},
        "description": (
            "Region [left, top, right, bottom] as fractions of the page, each"
            " 0 to 1, for example [0.5, 0.5, 1, 1] for the lower right quarter."
        ),
    },
)
if VISION:
  TOOLS.insert(2, VIEW_TOOL)
# Runs in the task container: renders the page, crops, scales to 2000 px and writes a PNG or JPEG. Exit 9: no image tools.
VIEW_SCRIPT = r"""
import sys, os, subprocess, glob, tempfile
src, page, box, out = sys.argv[1], int(sys.argv[2]), [float(v) for v in sys.argv[3].split(",")], sys.argv[4]
try:
    from PIL import Image
except ImportError:
    sys.exit(9)
Image.MAX_IMAGE_PIXELS = None
if open(src, "rb").read(5) == b"%PDF-":
    # render only the region, at the resolution that fills the picture: sharp small text, and no 600 dpi full A0 page in memory
    def res(wpt, hpt):
        return int(max(36, min(600, 72 * 2000 / max((box[2] - box[0]) * wpt, (box[3] - box[1]) * hpt, 1))))
    try:
        import fitz
        doc = fitz.open(src)
        if not 1 <= page <= len(doc): sys.exit("the pdf has %d page(s)" % len(doc))
        pg = doc[page - 1]; r = pg.rect; dpi = res(r.width, r.height)
        clip = fitz.Rect(r.x0 + box[0] * r.width, r.y0 + box[1] * r.height, r.x0 + box[2] * r.width, r.y0 + box[3] * r.height)
        pix = pg.get_pixmap(dpi=dpi, alpha=False, clip=clip)
        im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        full = (int(r.width * dpi / 72), int(r.height * dpi / 72))
    except ImportError:
        d = tempfile.mkdtemp()
        try:
            info = subprocess.run(["pdfinfo", "-f", str(page), "-l", str(page), src], capture_output=True, text=True).stdout
            size = [l.split("size:")[1].split() for l in info.splitlines() if "size:" in l and "pts" in l]
            rot = [int(l.split("rot:")[1]) for l in info.splitlines() if " rot:" in l]
            wpt, hpt = (float(size[0][0]), float(size[0][2])) if size else (612.0, 792.0)
            if rot and rot[0] % 180: wpt, hpt = hpt, wpt
            dpi = res(wpt, hpt); k = dpi / 72
            r = subprocess.run(["pdftoppm", "-r", str(dpi), "-f", str(page), "-l", str(page), "-x", str(int(box[0] * wpt * k)), "-y", str(int(box[1] * hpt * k)),
                                "-W", str(max(1, int((box[2] - box[0]) * wpt * k))), "-H", str(max(1, int((box[3] - box[1]) * hpt * k))), "-png", src, d + "/p"], capture_output=True, text=True)
        except FileNotFoundError:
            sys.exit(9)
        got = glob.glob(d + "/p*.png")
        if not got: sys.exit("could not render page %d: %s" % (page, r.stderr[-200:]))
        im = Image.open(got[0]); full = (int(wpt * k), int(hpt * k))
else:
    im = Image.open(src)
    if page > 1: im.seek(page - 1)
    full = None
if im.mode not in ("RGB", "L"):
    im = im.convert("RGBA"); bg = Image.new("RGB", im.size, "white"); bg.paste(im, mask=im.split()[3]); im = bg
w, h = full or im.size
if not full:
    im = im.crop((int(box[0] * w), int(box[1] * h), max(int(box[2] * w), int(box[0] * w) + 1), max(int(box[3] * h), int(box[1] * h) + 1)))
size = im.size
im.thumbnail((2000, 2000), Image.LANCZOS)
im.save(out, "PNG")
if os.path.getsize(out) > 4 << 20: im.convert("RGB").save(out, "JPEG", quality=88)
print("page %dx%d px, region %dx%d px, shown at %dx%d px" % (w, h, *size, *im.size))
"""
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


def image_type(data: bytes) -> str | None:
  """MIME type of image bytes a model accepts, or None."""
  if data.startswith(b"\x89PNG"):
    return "image/png"
  if data.startswith(b"\xff\xd8\xff"):
    return "image/jpeg"
  if data.startswith(b"GIF8"):
    return "image/gif"
  if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
    return "image/webp"
  return None


def has_image(message: dict[str, Any]) -> bool:
  """True if the message carries an image part."""
  content = message.get("content")
  return isinstance(content, list) and any(p.get("type") == "image_url" for p in content)


def without_image(message: dict[str, Any]) -> dict[str, Any]:
  """The same message with its images replaced by a note."""
  text = " ".join(p.get("text", "") for p in message["content"] if p.get("type") == "text")
  return {"role": message["role"], "content": text + " [image removed; call view_image again if needed]"}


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
    elif isinstance(content, list) and content:
      out[i] = {**m, "content": [*content[:-1], {**content[-1], "cache_control": {"type": "ephemeral"}}]}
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
    elif has_image(m):
      items.append({"role": m["role"], "content": [
          {"type": "input_text", "text": p["text"]} if p["type"] == "text"
          else {"type": "input_image", "image_url": p["image_url"]["url"]}
          for p in m["content"]
      ]})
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
    self.container_note = ""  # tools of the task container, for author and reviewer
    self.new_images: list[dict[str, Any]] = []  # image parts to send after this turn's tool results
    self.images_ok = VISION  # False once the endpoint refuses images
    self.image_refusals = 0  # refusals since the endpoint last accepted a request with a picture
    self.delivery_nudges = 0  # answers sent back because nothing was written
    self.named_reported: set[str] = set()  # named files the model has already been asked about
    self.reminders = list(REMIND_AT)
    self.commands: list[str] = []  # text of every tool call, to know which input files were opened
    self.time_total: float | None = None
    self.scripts: dict[str, str] = {}  # python scripts in the work directory that ran once -> ok | failed | unknown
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
    """Runs the loop, then makes sure a deliverable script that once ran is not left broken (DJO² keep-working)."""
    text = await self._run()
    try:
      await self.keep_working_version()
    except Exception as exc:  # never lose the answer over this check
      await self.session.log(f"DJO² keep-working check skipped: {str(exc)[:120]}")
    return text

  async def _run(self) -> str:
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
    self.time_total = left
    self.messages = [
        {
            "role": "system",
            "content": SYSTEM.format(
                workdir=self.session.workdir,
                mcp=mcp,
                minutes=int(left / 60) if left else "unlimited",
                images=IMAGES_VISION if VISION else IMAGES_TEXT_ONLY,
            ),
        },
        {"role": "user", "content": self.session.instruction},
    ]
    await self.mark_start()
    inventory = await self.inventory()
    if inventory:
      self.container_note = "\n\nContainer tools (measured at start): " + inventory
      self.messages[-1]["content"] += self.container_note
    drawings = await self.read_drawings()
    if drawings:
      self.messages[-1]["content"] += drawings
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
        if visible(reply.text) and self.delivery_nudges < DELIVERY_NUDGES and self.time_to_deliver():
          # first of all gates: verifying or reviewing an empty delivery costs an hour and proves nothing
          missing = await self.nothing_written()
          if missing is not None:
            self.delivery_nudges += 1
            await self.session.log(f"DJO² delivery gate {self.delivery_nudges}: nothing written yet")
            self.messages.append({"role": "user", "content": DELIVERY_PROMPT.format(extra=missing)})
            continue
        if visible(reply.text) and self.time_for_verification():
          new = [n for n in await self.missing_named_files() if n not in self.named_reported]
          if new:
            self.named_reported.update(new)
            await self.session.log(f"DJO² named files: {len(new)} not found: {', '.join(new)[:300]}")
            self.messages.append({"role": "user", "content": NAMED_PROMPT.format(missing=", ".join(new))})
            continue
        if visible(reply.text) and not self.verified and self.time_for_verification():
          # DJO² gate: one verification pass against the requirements ledger before the answer is final
          self.verified = True
          unopened = await self.unopened_inputs()
          self.messages.append({"role": "user", "content": VERIFY_PROMPT + (UNOPENED_NOTE.format(files=", ".join(unopened)) if unopened else "")})
          continue
        if visible(reply.text) and self.reviews < REVIEWS and self.time_for_review():
          # DJO² team: an independent reviewer (fresh context, same model) checks the work; the author fixes
          self.reviews += 1
          findings = await self.review()
          if findings and not NO_DEFECTS.match(findings):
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
        long = self.time_for_verification()
        if not visible(reply.text) and nudges >= EMPTY_TURNS and long and self.delivery_nudges < DELIVERY_NUDGES:
          # DJO²: several empty turns (hidden reasoning used up the output, a malformed call) must not end a long task that has delivered nothing
          missing = await self.nothing_written()
          if missing is not None:
            self.delivery_nudges, nudges = self.delivery_nudges + 1, 0
            await self.session.log(f"DJO² delivery gate {self.delivery_nudges}: empty turns and nothing written yet")
            self.messages.append({"role": "user", "content": DELIVERY_PROMPT.format(extra=missing)})
            continue
        if visible(reply.text) or nudges >= (EMPTY_TURNS if long else 2):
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
        self.messages[-1]["content"] += f"\n[{int(left // 60)} minutes left]" + await self.reminder(left)
      self.send_images()
      if self.prompt_tokens > self.compact_at():
        await self.compact()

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
        {"role": "user", "content": REVIEW_PROMPT + self.session.instruction + self.container_note},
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
        self.send_images()
        if self.prompt_tokens > self.compact_at():
          await self.compact()
    except (OutOfTime, CutOff, openai.APIError, StreamCut) as exc:
      await self.session.log(f"DJO² review stopped: {str(exc)[:200]}")
    finally:
      self.messages, self.prompt_tokens = saved, saved_tokens
    await self.session.log(f"DJO² review {self.reviews} findings: {findings[:300]!r}")
    return findings

  async def mark_start(self) -> None:
    """Stamps the start time in the container, so the gate can tell new files from those the task shipped."""
    try:
      await self.session.exec(f"touch {DELIVERY_MARK}", 30)
    except Exception as exc:  # the gate then stays silent; the run goes on
      await self.session.log(f"DJO² delivery gate off: {str(exc)[:120]}")

  async def note_run(self, command: str, result: dict[str, Any]) -> None:
    """Remembers, per python script in the work directory, its last version that ran with exit 0 (a copy outside the work
    directory) and whether its latest run failed. gpt-oss-20b (run 51131791552) produced a valid IFC once and then broke
    solution.py by editing it until the end."""
    m = KEEP_RUN.match(command.strip())
    if not m:
      # run in a way this check cannot judge (pipe, heredoc, chain): its latest state is unknown, so do not call it broken
      for path in self.scripts:
        if posixpath.basename(path) in command:
          self.scripts[path] = "unknown"
      return
    path = posixpath.normpath(posixpath.join(self.session.workdir, m.group("dir") or "", m.group("script")))
    if not path.startswith(self.session.workdir.rstrip("/") + "/"):
      return  # scratch scripts are not deliverables
    if result.get("exit_code") != 0 or result.get("timed_out"):
      if path in self.scripts:
        self.scripts[path] = "failed"
        # keep the failing text too: a script edited afterwards may be repaired, and only this one is known to be broken
        await self.session.exec(f"cp -p {shlex.quote(path)} {shlex.quote(KEEP_DIR + path + '.failed')}", 30)
      return
    copy = shlex.quote(KEEP_DIR + path)
    r = await self.session.exec(f"mkdir -p {shlex.quote(posixpath.dirname(KEEP_DIR + path))} && cp -p {shlex.quote(path)} {copy}", 60)
    if r.get("exit_code") == 0:
      self.scripts[path] = "ok"

  async def keep_working_version(self) -> None:
    """At the end: puts back the last working version of a script that is broken now (its latest run failed, or it no longer
    parses). Only the script itself is restored and nothing is executed: re-running a generator here could overwrite
    deliverables the agent finished by other means, and restoring older deliverables would throw away later work."""
    left = self.session.time_left()
    if not self.scripts or (left is not None and left < 60):
      return
    for path, state in self.scripts.items():
      here, copy = shlex.quote(path), shlex.quote(KEEP_DIR + path)
      parses = "python3 -c 'import sys; compile(open(sys.argv[1], \"rb\").read(), sys.argv[1], \"exec\")' " + here
      broken = f"! {parses} 2>/dev/null"
      if state == "failed":
        broken = f"{{ cmp -s {here} {shlex.quote(KEEP_DIR + path + '.failed')} || {broken}; }}"
      # a deleted script was removed on purpose: leave it
      r = await self.session.exec(
          f"[ -f {here} ] && [ -f {copy} ] && ! cmp -s {here} {copy} && {broken} && cp -p {copy} {here} && echo restored", 60)
      if "restored" in (r.get("output") or ""):
        await self.session.log(f"DJO² keep-working: {path} was left broken; restored its last version that ran")

  async def inventory(self) -> str:
    """Programs and python packages present in the task container ('' if the check fails)."""
    try:
      r = await self.session.exec(INVENTORY_SCRIPT, 30)
    except Exception:
      return ""
    return " ".join((r.get("output") or "").split())[:800] if r.get("exit_code") == 0 else ""

  async def read_drawings(self) -> str:
    """OCR of the input images into /tmp/djo2_drawings.txt; a note for the task message, or '' if nothing was read."""
    try:
      # a model that sees the drawings itself only needs the OCR as a second source: 2 minutes, and never over 3 % of the task
      left = self.session.time_left()
      budget = int(max(10, min(120 if VISION else 390, 390 if left is None else left * 0.03)))
      r = await self.session.exec(f"DJO2_OCR_SEC={budget}\n" + OCR_SCRIPT, budget + 30)
    except Exception:
      return ""
    m = re.search(r"images=(\d+) chars=(\d+)", r.get("output") or "")
    if r.get("exit_code") != 0 or not m or m.group(1) == "0":
      return ""
    await self.session.log(f"DJO² drawings: OCR of {m.group(1)} image(s), {m.group(2)} characters")
    return (f"\n\nThe harness read the text on {m.group(1)} input image(s) with OCR into /tmp/djo2_drawings.txt "
            f"({m.group(2)} characters; titles, dimensions, tags, notes, legends). Read it before deciding what is possible. "
            + ("Use it to find what matters, then look at the drawings themselves with view_image; " if VISION else "") +
            "OCR misses geometry and may misread characters: combine it with image analysis where positions matter, "
            "record every value you take from it and every assumption in the ledger, and never stop because the inputs are drawings.")

  async def nothing_written(self) -> str | None:
    """'' or a short note if no file in the work directory is newer than the start stamp; None if files were written
    or the check cannot run (never blocks an answer on its own failure)."""
    try:
      r = await self.session.exec(
          f"[ -e {DELIVERY_MARK} ] || exit 3; find . -xdev \\( -name .git -o -name __pycache__ -o -name .venv \\) -prune "
          f"-o -type f -newer {DELIVERY_MARK} -print 2>/dev/null | head -5", 60)
    except Exception:
      return None
    if r.get("exit_code") != 0:
      return None
    if (r.get("output") or "").strip():
      return None
    stub = await self.session.exec("grep -rIl -m1 -i 'stub' --include='*.py' . 2>/dev/null | head -3", 30)
    names = (stub.get("output") or "").split()
    return f" ({', '.join(names)} is still the stub)" if names else ""

  async def missing_named_files(self) -> list[str]:
    """File names from the task text that exist nowhere in the places the task names. [] if the check cannot run."""
    paths = list(dict.fromkeys(NAMED_FILE.findall(self.session.instruction)))
    names: dict[str, str] = {}  # one entry per name, shown as first written
    for p in paths:
      names.setdefault(posixpath.basename(p), p)
    if not names or len(names) > MAX_NAMED:
      return []
    # the work directory and the top folder of every absolute path in the task, never the whole system
    roots = {self.session.workdir} | {"/" + p.split("/")[1] for p in paths if p.startswith("/") and p.count("/") > 1}
    roots -= {"/", "/proc", "/sys", "/dev", "/usr", "/etc", "/lib", "/bin", "/root", "/tmp"} - {self.session.workdir}
    command = " ".join(shlex.quote(a) for a in ("bash", "-c", NAMED_SCRIPT, "djo2", " ".join(sorted(roots)), *names))
    try:
      r = await self.session.exec(command, 60)
    except Exception:
      return []
    out = (r.get("output") or "").splitlines()
    if r.get("exit_code") != 0 or "CHECKED" not in out:
      return []
    return [names[n] for n in (line[8:] for line in out if line.startswith("MISSING ")) if n in names]

  async def unopened_inputs(self) -> list[str]:
    """Input documents in the work directory that no tool call has named. [] if there are too many to be useful or the check fails."""
    kinds = " -o ".join(f"-iname '*.{k}'" for k in INPUT_KINDS)
    try:
      r = await self.session.exec(
          f"[ -e {DELIVERY_MARK} ] || exit 3; find . -xdev \\( -name '.*' -a ! -name . -o -name node_modules -o -name __pycache__ \\) -prune "
          f"-o -type f \\( {kinds} \\) ! -newer {DELIVERY_MARK} -print 2>/dev/null | head -400", 60)
    except Exception:
      return []
    if r.get("exit_code") != 0:
      return []
    said = "\n".join(self.commands).lower()
    files = [f[2:] if f.startswith("./") else f for f in (r.get("output") or "").splitlines() if f.strip()]
    # named by file name, or swept up by a pattern such as *.csv
    left = [f for f in files if posixpath.basename(f).lower() not in said and "*" + posixpath.splitext(f)[1].lower() not in said]
    return left if 0 < len(left) <= MAX_UNOPENED else []

  async def reminder(self, left: float) -> str:
    """A note for the model when half and 80 % of the time are used and files the task names do not exist yet."""
    if not self.time_total or not self.reminders or left > self.time_total * (1 - self.reminders[0]):
      return ""
    while self.reminders and left <= self.time_total * (1 - self.reminders[0]):
      share = self.reminders.pop(0)
    missing = await self.missing_named_files()
    what = f"these files named in the task do not exist yet: {', '.join(missing)}" if missing else ""
    if not what and await self.nothing_written() is not None:
      what = "nothing has been written in the work directory yet"
    if not what:
      return ""
    await self.session.log(f"DJO² reminder at {int(share * 100)} %: {what[:300]}")
    return f"\n[{int(share * 100)} % of the time is used and {what}. Write a complete first version of every deliverable now, then improve it.]"

  def time_to_deliver(self) -> bool:
    """True if a minimal deliverable can still be written before the wrap-up window (shorter than a verification pass)."""
    left = self.session.time_left()
    return left is None or left > self.finish_margin + DELIVERY_MIN_SEC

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
    # DJO²: seconds are left, so they go into the summary and not into hidden reasoning
    effort = self.effort
    if effort:
      self.effort = {"reasoning_effort": "low"}
    try:
      text = visible(
          (
              await self.complete(tool_choice="none", reserve=reserve, head="")
          ).text
      )
    except (CutOff, openai.OpenAIError, OutOfTime):
      text = ""
    finally:
      self.effort = effort
    return text or self.session.final_message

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
        if self.image_refusals and any(map(has_image, self.messages)):
          self.image_refusals = 0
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
        if tries > 40:
          raise failure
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
        self.drop_images(error)
        or self.use_responses(error)
        or self.use_max_tokens(error)
        or self.drop_effort(error)
        or self.shrink_output(error)
    )

  def send_images(self) -> None:
    """Adds the images viewed in this turn as one user message: a tool result can only hold text."""
    if self.new_images:
      self.messages.append({"role": "user", "content": self.new_images})
      self.new_images = []

  def drop_images(self, error: str) -> bool:
    """Falls back to text only when the endpoint refuses images. True if there were images to remove."""
    if not self.images_ok or not IMAGE_REFUSED.search(error) or not any(map(has_image, self.messages)):
      return False
    # DJO²: one unusable picture must not blind the agent for hours. First take out only the newest one; a second refusal
    # before any picture was accepted again means the endpoint takes none.
    if not self.image_refusals:
      self.image_refusals = 1
      n = max(i for i, m in enumerate(self.messages) if has_image(m))
      self.messages[n] = without_image(self.messages[n])
      return True
    self.images_ok = False
    self.messages = [without_image(m) if has_image(m) else m for m in self.messages]
    return True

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
            4 * IMAGE_TOKENS * sum(p.get("type") == "image_url" for p in m["content"]) + 200
            if has_image(m)
            else len(json.dumps({k: v for k, v in m.items() if k != "output_items"}))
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
    self.commands.append(json.dumps(args, ensure_ascii=False))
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
          **({"view_image": self.view_image} if VISION else {}),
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
    try:
      await self.note_run(command, result)
    except taskbridge.TaskError as exc:  # bookkeeping must never hide the command's own result
      await self.session.log(f"DJO² keep-working note skipped: {str(exc)[:120]}")
    note = " (timed out)" if result.get("timed_out") else ""
    return (
        "exit code"
        f" {result['exit_code']}{note}\n{result['output'] or '(no output)'}"
    ) + (RAW_HINT if RAW_READ.search(command) else "")

  async def read_file(self, path: str) -> str:
    """Reads a UTF-8 text file from `path` in the task container.

    Args:
      path: File path inside the task container.

    Returns:
      Decoded file contents, or a notice if the file is binary or empty.
    """
    if DOCUMENT.search(path):
      r = await self.session.exec(" ".join(shlex.quote(a) for a in ("python3", "-c", EXTRACT_SCRIPT, self.path(path))), 120)
      if r.get("exit_code") == 0 and (r.get("output") or "").strip():
        return r["output"]
    data = await self.session.read_file(self.path(path))
    if b"\0" in data[:8192] or data[:5] == b"%PDF-":
      return (
          f"{path} is a binary file ({len(data)} bytes); inspect it with bash"
          " (python3, unzip -l, ...)"
      )
    return data.decode("utf-8", "replace") or "(empty file)"

  async def view_image(self, path: str, page: int = 1, crop: list[float] | None = None) -> str:
    """Queues an image or pdf page of the task container for the model to look at."""
    if not self.images_ok:
      return "error: this model endpoint takes no images; use OCR (tesseract, pdftotext) with bash"
    box = [min(1.0, max(0.0, float(v))) for v in (crop or [0, 0, 1, 1])]
    if len(box) != 4 or box[2] <= box[0] or box[3] <= box[1]:
      return "error: crop must be [left, top, right, bottom] as fractions with left < right and top < bottom"
    full = self.path(path)
    out = f"/tmp/djo2_view_{len(self.messages)}_{len(self.new_images)}.img"
    command = " ".join(shlex.quote(a) for a in (
        "python3", "-c", VIEW_SCRIPT, full, str(taskbridge.positive_int(page, 1)), ",".join(f"{v:.5f}" for v in box), out))
    done = await self.session.exec(command, 120)
    note = (done.get("output") or "").strip()[-300:]
    if done.get("exit_code") == 0:
      data = await self.session.read_file(out)
    else:
      # no Pillow or pdf renderer in the container: send the file itself if it already is a small image
      try:
        data = await self.session.read_file(full)
      except taskbridge.TaskError as exc:
        return f"error: {exc}"
      if not image_type(data) or len(data) > MAX_IMAGE_BYTES:
        return f"error: cannot show {path}: {note or 'no image tools in the container'}"
      note = "whole image (crop not available in this container)" if crop else "whole image"
    mime = image_type(data)
    if not mime or len(data) > MAX_IMAGE_BYTES:
      return f"error: cannot show {path}: not an image, or too large; pass a smaller crop"
    label = f"{path}, page {page}" if page and int(page) > 1 else path
    self.new_images += [
        {"type": "text", "text": f"Image from view_image: {label} ({note})"},
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(data).decode()}"}},
    ]
    return f"{label}: {note}. The image follows."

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
    pictures = [n for n, m in enumerate(self.messages) if has_image(m)]
    for n in pictures[:-1] if force else pictures[:-KEEP_IMAGES]:
      self.messages[n] = without_image(self.messages[n])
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

