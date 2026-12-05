# Copyright 2026 Ta-Yoshua Lubuimi (DJO² IA). Licensed under the Apache License, Version 2.0.
"""Scripted OpenAI-compatible model for testing the harness plumbing in `kit check` (no real model, no keys).

It solves the kit's two check tasks deterministically from the conversation: the smoke task (write hello.txt)
and the MCP task (call the server's secret_word tool, write mcp.txt). Any other prompt gets "done".
Supports streaming and non-streaming /v1/chat/completions with tool calls. Logs every request to mock.log.
"""
import json, re, sys, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOG = open(sys.argv[2] if len(sys.argv) > 2 else "mock.log", "a", buffering=1)


def decide(body):
    msgs = body.get("messages", [])
    tools = [t.get("function", {}).get("name") for t in body.get("tools", []) or []]
    text = "\n".join(m.get("content", "") for m in msgs if isinstance(m.get("content"), str))
    tool_results = [m for m in msgs if m.get("role") == "tool"]
    last_user = next((m.get("content", "") for m in reversed(msgs) if m.get("role") == "user"), "")
    LOG.write(json.dumps({"tools": tools, "n": len(msgs), "last_user": str(last_user)[:120]}) + "\n")
    if "DJO² gate" in str(last_user):  # verification pass requested by the harness
        return {"content": "Verified against the ledger: the deliverable exists and is correct. done"}
    if "hello.txt" in text and "write_file" in tools:
        if not any("hello.txt" in json.dumps(m) for m in tool_results) and not any(
                "hello.txt" in json.dumps(m.get("tool_calls", "")) for m in msgs if m.get("role") == "assistant"):
            return {"tool": ("write_file", {"path": "/app/hello.txt", "content": "HELLO\n"})}
        return {"content": "done"}
    if "secret_word" in text:
        sw = next((t for t in tools if t and t.endswith("secret_word")), None)
        word = None
        for m in tool_results:
            hit = re.search(r"MCP-[0-9A-F]{8}", str(m.get("content", "")))
            if hit:
                word = hit.group(0)
        wrote = any("mcp.txt" in json.dumps(m.get("tool_calls", "")) for m in msgs if m.get("role") == "assistant")
        if word is None and sw:
            return {"tool": (sw, {})}
        if word is None and "mcp_call" in tools:
            return {"tool": ("mcp_call", {"server": "apps", "tool": "secret_word", "arguments": {}})}
        if word and not wrote:
            return {"tool": ("write_file", {"path": "/app/mcp.txt", "content": word})}
        return {"content": "done"}
    return {"content": "done"}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200); self.send_header("content-type", "application/json"); self.end_headers()
        self.wfile.write(json.dumps({"object": "list", "data": [{"id": "mock-model", "object": "model"}]}).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
        d = decide(body)
        cid, created, model = "chatcmpl-" + uuid.uuid4().hex[:12], int(time.time()), body.get("model", "mock-model")
        usage = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}
        if "tool" in d:
            name, args = d["tool"]
            call = {"id": "call_" + uuid.uuid4().hex[:8], "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
            msg, finish = {"role": "assistant", "content": None, "tool_calls": [call]}, "tool_calls"
        else:
            msg, finish = {"role": "assistant", "content": d["content"]}, "stop"
        if body.get("stream"):
            self.send_response(200); self.send_header("content-type", "text/event-stream"); self.end_headers()
            delta = dict(msg)
            if "tool_calls" in delta:
                delta["tool_calls"] = [{"index": 0, **delta["tool_calls"][0]}]
            for chunk in ({"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                          {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "usage": usage}):
                chunk.update({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model})
                self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n"); self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            out = {"id": cid, "object": "chat.completion", "created": created, "model": model,
                   "choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": usage}
            self.send_response(200); self.send_header("content-type", "application/json"); self.end_headers()
            self.wfile.write(json.dumps(out).encode())


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", int(sys.argv[1]) if len(sys.argv) > 1 else 8000), H).serve_forever()
