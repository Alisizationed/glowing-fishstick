"""Mint a JupyterHub API token via form login (password from env JHUB_PW).

Prints only non-secret diagnostics; writes the token to the path in argv[3].
Usage: JHUB_PW=... python jhub_token.py <base_url> <username> <token_out_path>
"""
import os
import re
import sys

import requests

base = sys.argv[1].rstrip("/")
user = sys.argv[2]
out_path = sys.argv[3]
pw = os.environ.get("JHUB_PW", "")

s = requests.Session()
s.headers.update({"User-Agent": "setup-client"})

# 1) GET login page -> _xsrf (hidden input and/or cookie)
r = s.get(f"{base}/hub/login", timeout=20)
m = re.search(r'name="_xsrf"\s+value="([^"]+)"', r.text)
xsrf = m.group(1) if m else s.cookies.get("_xsrf")
print("login page:", r.status_code, "xsrf:", "yes" if xsrf else "no")

# 2) POST credentials (JupyterHub checks Origin/Referer on POSTs)
data = {"username": user, "password": pw}
if xsrf:
    data["_xsrf"] = xsrf
login_headers = {"Origin": base, "Referer": f"{base}/hub/login"}
r = s.post(f"{base}/hub/login", data=data, headers=login_headers, timeout=20, allow_redirects=True)
logged_in = ("logout" in r.text.lower()) or (r.url and "/login" not in r.url)
print("after login:", r.status_code, "url:", r.url, "ok:", logged_in)
if not logged_in and "password" in r.text.lower() and "invalid" in r.text.lower():
    print("LOGIN_REJECTED: server reports invalid username/password")

# refresh xsrf from cookie for the API call
xsrf = s.cookies.get("_xsrf", xsrf)

# 3) mint token via Hub API
headers = {"Origin": base, "Referer": f"{base}/hub/token"}
if xsrf:
    headers["X-XSRFToken"] = xsrf
r = s.post(f"{base}/hub/api/users/{user}/tokens", json={"note": "automation", "expires_in": 86400},
           headers=headers, timeout=20)
print("token request:", r.status_code)
if r.status_code in (200, 201):
    tok = r.json().get("token", "")
    if tok:
        open(out_path, "w", encoding="utf-8").write(tok)
        print("TOKEN_OK len", len(tok))
        sys.exit(0)
print("TOKEN_FAIL:", r.text[:300])
sys.exit(1)
