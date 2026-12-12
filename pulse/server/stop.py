"""Stop the Pulseproof backend and its tunnel on the GPU server (only our processes).

    python pulse/src/jhub_exec.py <hub> <token_file> < pulse/server/stop.py
"""
import getpass, os, signal, subprocess

W = "/mnt/nas500/anastasia_danu_pulse"
CF = f"{W}/bin/cloudflared"
me = getpass.getuser()
out = subprocess.run(["ps", "-u", me, "-o", "pid=,args="], capture_output=True, text=True).stdout
n = 0
for line in out.splitlines():
    pid, args = line.strip().split(None, 1)
    if "uvicorn app:app" in args or f"{CF} tunnel" in args:
        os.kill(int(pid), signal.SIGKILL)
        print("stopped:", args[:70])
        n += 1
print("stopped", n, "process(es)")
