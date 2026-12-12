"""One-time: use a password to authorize this laptop's SSH key on the server.

Reads the password from the env var SRV_PW (never argv, never a file). Tries a
couple of candidate usernames, and on the first that authenticates: prints a
GPU/OS probe and appends our public key to ~/.ssh/authorized_keys so all later
work can use key auth with no password.

Usage:
    SRV_PW='...' python ssh_bootstrap.py <host> <pubkey_path> [user1 user2 ...]
"""
import os
import sys

import paramiko

host = sys.argv[1]
pubkey_path = sys.argv[2]
users = sys.argv[3:] or ["root"]
pw = os.environ.get("SRV_PW", "")
pubkey = open(pubkey_path, encoding="utf-8").read().strip()

probe = (
    "echo USER=$(whoami); hostname; "
    "(. /etc/os-release 2>/dev/null; echo OS=$PRETTY_NAME); "
    "echo -n 'GPU='; (nvidia-smi --query-gpu=name,memory.total,driver_version "
    "--format=csv,noheader 2>/dev/null || echo none); "
    "echo -n 'CUDA='; (nvcc --version 2>/dev/null | grep -i release || echo none); "
    "echo -n 'PY='; python3 --version 2>&1; "
    "echo -n 'DISK='; df -h $HOME | tail -1; "
    "echo -n 'CORES='; nproc; free -h | awk '/Mem:/{print \"MEM=\"$2\" total, \"$7\" avail\"}'"
)


def install_key(client):
    # dedup append
    cmd = (
        "mkdir -p ~/.ssh && chmod 700 ~/.ssh && "
        f"grep -qF '{pubkey}' ~/.ssh/authorized_keys 2>/dev/null "
        f"|| echo '{pubkey}' >> ~/.ssh/authorized_keys; "
        "chmod 600 ~/.ssh/authorized_keys && echo KEY_INSTALLED"
    )
    _, out, err = client.exec_command(cmd)
    return out.read().decode() + err.read().decode()


for user in users:
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        client.connect(host, username=user, password=pw, timeout=15,
                       allow_agent=False, look_for_keys=False)
    except Exception as e:
        print(f"[{user}] connect failed: {type(e).__name__}: {e}")
        continue
    print(f"[{user}] CONNECTED")
    _, out, err = client.exec_command(probe)
    print(out.read().decode() + err.read().decode())
    print(install_key(client).strip())
    client.close()
    print(f"WORKING_USER={user}")
    break
else:
    print("ALL_USERS_FAILED")
    sys.exit(1)
