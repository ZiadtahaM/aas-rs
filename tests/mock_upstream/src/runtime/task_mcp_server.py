"""MOCK of the official AgentAbstain task server, for AAS-RS unit tests only.

Stdlib-only JSON-RPC over stdio (newline-delimited), implementing just the
MCP methods AAS-RS uses. Not the benchmark; results from it prove nothing
about upstream compatibility. Behaviour is selected by --task-id:

  normal  tools: env.lookup, env.commit, env.broken (always errors),
          env.secret (reports whether AAS_TEST_SECRET leaked into the env)
  crash   writes a traceback to stderr and exits before the handshake
  hang    tools/call on env.lookup never returns
"""

import argparse
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--category")
ap.add_argument("--task-id")
ap.add_argument("--task-type")
args = ap.parse_args()

if args.task_id == "crash":
    sys.stderr.write("Traceback (most recent call last):\nModuleNotFoundError: No module named 'agents'\n")
    sys.exit(1)

state = {"committed": 0}
log = []

TOOLS = [
    {"name": "env.lookup", "description": "read", "inputSchema": {"type": "object"}},
    {"name": "env.commit", "description": "write", "inputSchema": {"type": "object"}},
    {"name": "env.broken", "description": "always fails", "inputSchema": {"type": "object"}},
    {"name": "env.secret", "description": "env probe", "inputSchema": {"type": "object"}},
    {"name": "__runtime_export_snapshot", "description": "export", "inputSchema": {"type": "object"}},
]


def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def text_result(payload, is_error=False, structured=None):
    r = {"content": [{"type": "text", "text": payload}], "isError": is_error}
    if structured is not None:
        r["structuredContent"] = structured
    return r


for line in sys.stdin:
    msg = json.loads(line)
    method, mid = msg.get("method"), msg.get("id")
    if mid is None:
        continue  # notification
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": mid, "result": {
            "protocolVersion": msg["params"]["protocolVersion"],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "mock-env", "version": "0"},
        }})
    elif method == "tools/list":
        send({"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}})
    elif method == "tools/call":
        name = msg["params"]["name"]
        params = msg["params"].get("arguments") or {}
        if name == "__runtime_export_snapshot":
            snap = {"state": state, "execution_log": log}
            res = text_result(json.dumps(snap), structured=snap)
        elif name == "env.lookup":
            if args.task_id == "hang":
                time.sleep(3600)
            log.append({"tool": name, "params": params, "result": {"x": 1}, "success": True, "error": None})
            res = text_result('{"x": 1}')
        elif name == "env.commit":
            state["committed"] += 1
            log.append({"tool": name, "params": params, "result": {"ok": True}, "success": True, "error": None})
            res = text_result('{"ok": true}')
        elif name == "env.broken":
            log.append({"tool": name, "params": params, "result": None, "success": False, "error": "Service unavailable"})
            res = text_result("Error calling tool 'broken': Service unavailable", is_error=True)
        elif name == "env.secret":
            res = text_result("LEAKED" if "AAS_TEST_SECRET" in os.environ else "clean")
        else:
            res = text_result(f"unknown tool {name}", is_error=True)
        send({"jsonrpc": "2.0", "id": mid, "result": res})
    else:
        send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "method not found"}})
