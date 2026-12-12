"""Start the Pulseproof backend + a cloudflared quick tunnel on the GPU server.

Run through jhub_exec (stdlib only, executes in the hub kernel):
    python pulse/src/jhub_exec.py <hub> <token_file> < pulse/server/launch.py

Order matters: stop any old instance, bind a port the OS reports free, start
uvicorn detached, and open the tunnel ONLY after our own /api/health answers
with our payload (a busy port once pointed a tunnel at someone else's service).
"""
import getpass, json, os, re, signal, socket, subprocess, time, urllib.request

W = "/mnt/nas500/anastasia_danu_pulse"
SRV = f"{W}/server"
PY = f"{W}/genvenv/bin/python"
CF = f"{W}/bin/cloudflared"
me = getpass.getuser()


def mine():
    out = subprocess.run(["ps", "-u", me, "-o", "pid=,args="], capture_output=True, text=True).stdout
    for line in out.splitlines():
        pid, args = line.strip().split(None, 1)
        if "uvicorn app:app" in args or f"{CF} tunnel" in args:
            yield int(pid), args


for pid, args in mine():
    os.kill(pid, signal.SIGKILL)
    print("stopped old:", args[:70])

s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
uv_log = open(f"{SRV}/uvicorn.log", "w")
subprocess.Popen([PY, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", str(port)],
                 cwd=SRV, stdout=uv_log, stderr=subprocess.STDOUT, start_new_session=True)

health = None
for _ in range(60):                       # model + CUDA warm-up can take a while
    time.sleep(2)
    try:
        h = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=10).read())
        if h.get("ok") is True and "rppg" in h:
            health = h
            break
    except Exception:
        pass

if health is None:
    print("ABORT: backend did not come up; no tunnel opened.")
    print(open(f"{SRV}/uvicorn.log").read()[-1500:])
else:
    print("backend up on", port, "->", health["gpu"], "|", health["rppg"], "| thr", health["threshold"])
    cf_log = open(f"{SRV}/cloudflared.log", "w")
    subprocess.Popen([CF, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
                     stdout=cf_log, stderr=subprocess.STDOUT, start_new_session=True)
    url = None
    for _ in range(40):
        time.sleep(2)
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open(f"{SRV}/cloudflared.log").read())
        if m:
            url = m.group(0)
            break
    json.dump({"port": port, "url": url, "started": time.time()}, open(f"{SRV}/service.json", "w"))
    print("PUBLIC_URL", url)
