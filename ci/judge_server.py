# Copyright 2026 Ta-Yoshua Lubuimi (DJO² IA). Licensed under the Apache License, Version 2.0.
"""Local judge for dev runs on a CI machine: starts a small open model when the first grading request arrives.

The machine cannot hold the agent's model and a judge at once, and the agent's model reads too slowly to grade a document
within the verifier's 840 s (runs 51101613743, 51131791552, 51142430460). A job runs one task, and grading starts after the
agent has finished, so the agent's server is stopped first. Local grades are an approximation; Google re-scores with its judge.
Usage: judge_server.py PORT AGENT_PID_FILE -- <llama-server command with --port 8098>
"""
import http.client, os, signal, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UP_PORT = int(os.environ.get("JUDGE_UP_PORT", "8098"))
START_SEC = float(os.environ.get("JUDGE_START_SEC", "300"))


class Judge:
  def __init__(self, pid_file, command):
    self.pid_file, self.command, self.proc, self.lock = pid_file, command, None, threading.Lock()

  def healthy(self):
    try:
      c = http.client.HTTPConnection("127.0.0.1", UP_PORT, timeout=5); c.request("GET", "/health"); ok = c.getresponse().status == 200; c.close()
      return ok
    except OSError:
      return False

  def ready(self):
    with self.lock:
      if self.proc and self.proc.poll() is None and self.healthy():
        return True
      if self.proc is None or self.proc.poll() is not None:
        self.stop_agent()
        self.proc = subprocess.Popen(self.command, stdout=open("/tmp/judge.log", "ab"), stderr=subprocess.STDOUT)
        print("judge: starting", flush=True)
      end = time.time() + START_SEC
      while time.time() < end and self.proc.poll() is None:
        if self.healthy():
          print("judge: ready", flush=True); return True
        time.sleep(1)
      print("judge: did not start", flush=True); return False

  def stop_agent(self):
    """Frees the memory of the agent's model server (started by the same job)."""
    try:
      pid = int(open(self.pid_file).read())
      os.kill(pid, signal.SIGTERM)
      for _ in range(50):
        os.kill(pid, 0); time.sleep(0.2)
      os.kill(pid, signal.SIGKILL)
    except (OSError, ValueError):
      pass


class H(BaseHTTPRequestHandler):
  protocol_version, judge = "HTTP/1.1", None

  def log_message(self, *a):
    pass

  def do_POST(self):
    body = self.rfile.read(int(self.headers.get("content-length") or 0))
    if not self.judge.ready():
      self.send_error(503); return
    began, c = time.time(), http.client.HTTPConnection("127.0.0.1", UP_PORT, timeout=1200)
    try:
      c.request("POST", self.path, body, {"content-type": "application/json"}); r = c.getresponse(); data = r.read()
    except OSError:
      self.send_error(502); return
    finally:
      c.close()
    print(f"judge: HTTP {r.status} in {time.time() - began:.0f} s", flush=True)
    self.send_response(r.status); self.send_header("content-type", r.getheader("content-type") or "application/json")
    self.send_header("content-length", str(len(data))); self.end_headers(); self.wfile.write(data)


if __name__ == "__main__":
  cut = sys.argv.index("--")
  H.judge = Judge(sys.argv[2], sys.argv[cut + 1:])
  ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
