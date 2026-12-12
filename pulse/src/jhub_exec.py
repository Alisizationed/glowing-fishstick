"""Run Python code on a JupyterHub single-user server via API + kernel websocket.

Reads the token from a file (never argv) and the code to run from stdin.
Ensures the user's server is started, opens an IPython kernel, executes the
code, prints stream/error output, then shuts the kernel down.

Usage:
    python jhub_exec.py <hub_base_url> <token_file>  < code.py
"""
import json
import sys
import time
import uuid

import requests
from websocket import create_connection

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = sys.argv[1].rstrip("/")
TOKEN = open(sys.argv[2], encoding="utf-8").read().strip()
CODE = sys.stdin.read()
HDR = {"Authorization": f"token {TOKEN}"}


def hub_get(path):
    return requests.get(BASE + path, headers=HDR, timeout=30)


def hub_post(path, **kw):
    return requests.post(BASE + path, headers=HDR, timeout=60, **kw)


# 1) identify user
u = hub_get("/hub/api/user")
if u.status_code != 200:
    print("AUTH_FAIL", u.status_code, u.text[:200]); sys.exit(2)
u = u.json()
name = u["name"]
print(f"USER={name}")

# 2) ensure single-user server is running
def server_ready():
    uu = hub_get(f"/hub/api/users/{name}").json()
    s = (uu.get("servers") or {}).get("", {})
    return s.get("ready", False)

if not server_ready():
    print("starting server…")
    hub_post(f"/hub/api/users/{name}/server", data="{}")
    for i in range(120):  # up to ~6 min for first spawn
        if server_ready():
            break
        time.sleep(3)
    else:
        print("SERVER_NOT_READY"); sys.exit(3)
print("SERVER_READY")

svc = f"{BASE}/user/{name}"

# 3) start a kernel
k = hub_post(f"/user/{name}/api/kernels", data="{}")
if k.status_code not in (200, 201):
    print("KERNEL_FAIL", k.status_code, k.text[:200]); sys.exit(4)
kid = k.json()["id"]

# 4) execute over websocket
ws_url = svc.replace("http", "ws", 1) + f"/api/kernels/{kid}/channels"
ws = create_connection(ws_url, header=[f"Authorization: token {TOKEN}"], timeout=900)
msg_id = uuid.uuid4().hex
req = {
    "header": {"msg_id": msg_id, "username": "x", "session": uuid.uuid4().hex,
               "msg_type": "execute_request", "version": "5.3"},
    "parent_header": {}, "metadata": {},
    "content": {"code": CODE, "silent": False, "store_history": False,
                "user_expressions": {}, "allow_stdin": False, "stop_on_error": True},
    "channel": "shell",
}
ws.send(json.dumps(req))

try:
    while True:
        m = json.loads(ws.recv())
        if m.get("parent_header", {}).get("msg_id") != msg_id:
            continue
        t = m.get("msg_type")
        c = m.get("content", {})
        if t == "stream":
            sys.stdout.write(c.get("text", "")); sys.stdout.flush()
        elif t in ("execute_result", "display_data"):
            sys.stdout.write(c.get("data", {}).get("text/plain", "") + "\n")
        elif t == "error":
            sys.stdout.write("\n".join(c.get("traceback", [])) + "\n")
        elif t == "status" and c.get("execution_state") == "idle":
            break
finally:
    ws.close()
    requests.delete(f"{svc}/api/kernels/{kid}", headers=HDR, timeout=30)
