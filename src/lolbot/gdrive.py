"""Google Drive API (read-only) client for the Oracle's Elixir downloads.

Signs in with the user's own Google account through an OAuth "Desktop app" client the
user created in their own Google Cloud project. Scopes (chosen by the user 2026-12-21):
  drive.readonly  read/list files (the public Oracle's Elixir folder)
  drive.file      create/delete ONLY files this app creates: the temporary copies
To avoid the download quota on the heavily shared OE files, each file is copied into the
user's Drive, the copy is downloaded, and the copy is deleted (also after a failure;
leftover copies named "lolbot-tmp-*" are swept at the start of each run). Standard
library only.

Secrets live OUTSIDE the repo, in %USERPROFILE%\\.lolbot\\ (override with LOLBOT_SECRETS):
  google_client_secret.json   the OAuth client JSON downloaded from Google Cloud
  google_token.json           refresh token written by `login` (never commit it)

Usage:
    python -m lolbot.gdrive login        # one-time: opens a browser, stores the token
    python -m lolbot.gdrive check        # lists the OE folder through the API
"""
from __future__ import annotations

import base64
import hashlib
import http.server
import json
import os
import secrets
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path

SECRETS = Path(os.environ.get("LOLBOT_SECRETS", Path.home() / ".lolbot"))
CLIENT = SECRETS / "google_client_secret.json"
TOKEN = SECRETS / "google_token.json"
SCOPES = ["https://www.googleapis.com/auth/drive.readonly", "https://www.googleapis.com/auth/drive.file"]
SCOPE = " ".join(SCOPES)
TMP_PREFIX = "lolbot-tmp-"
AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
API = "https://www.googleapis.com/drive/v3"
UA = "lolbot-research/0.1"


class DriveError(RuntimeError):
    pass


def _client() -> dict:
    if not CLIENT.exists():
        raise DriveError(f"no OAuth client file at {CLIENT}; see docs/automation_setup.md")
    d = json.loads(CLIENT.read_text(encoding="utf-8"))
    c = d.get("installed") or d.get("web")
    if not c:
        raise DriveError(f"{CLIENT} is not an OAuth client JSON (expected an 'installed' key)")
    return c


def _post(url: str, data: dict) -> dict:
    req = urllib.request.Request(url, data=urllib.parse.urlencode(data).encode(),
                                 headers={"User-Agent": UA,
                                          "Content-Type": "application/x-www-form-urlencoded"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise DriveError(f"token endpoint HTTP {e.code}: {e.read()[:300]!r}")


def login() -> None:
    """Installed-app OAuth flow with PKCE and a one-shot loopback server."""
    c = _client()
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
    state = secrets.token_urlsafe(16)
    got: dict = {}

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            q = {k: v[0] for k, v in urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query).items()}
            if "code" in q or "error" in q:  # ignore favicon and other stray requests
                got.update(q)
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            msg = ("lolbot: sign-in received. You can close this tab." if "code" in q else
                   f"lolbot: Google returned an error: {q.get('error')}" if "error" in q else "lolbot: waiting")
            self.wfile.write(msg.encode())

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    srv.timeout = 5
    redirect = f"http://127.0.0.1:{srv.server_port}"
    url = AUTH_URL + "?" + urllib.parse.urlencode({
        "client_id": c["client_id"], "redirect_uri": redirect, "response_type": "code",
        "scope": SCOPE, "access_type": "offline", "prompt": "consent", "state": state,
        "code_challenge": challenge, "code_challenge_method": "S256"})
    print("Opening the Google sign-in page. If no browser opens, visit:\n" + url, flush=True)
    webbrowser.open(url)
    deadline = time.time() + 600
    while time.time() < deadline and "code" not in got and "error" not in got:
        srv.handle_request()  # returns after one request or srv.timeout seconds
    srv.server_close()
    if "error" in got:
        raise DriveError(f"Google returned an error: {got['error']} {got.get('error_description', '')}")
    if got.get("state") != state or "code" not in got:
        raise DriveError("sign-in timed out after 10 minutes (no answer from Google reached lolbot)")
    tok = _post(TOKEN_URL, {"code": got["code"], "client_id": c["client_id"],
                            "client_secret": c.get("client_secret", ""), "redirect_uri": redirect,
                            "grant_type": "authorization_code", "code_verifier": verifier})
    if "refresh_token" not in tok:
        raise DriveError("Google returned no refresh token; run login again")
    granted = set((tok.get("scope") or "").split())
    if granted and not set(SCOPES) <= granted:
        raise DriveError(f"sign-in did not grant both scopes (granted: {sorted(granted)}); "
                         "run login again and tick every permission")
    if granted - set(SCOPES):
        print(f"note: Google also granted {sorted(granted - set(SCOPES))}")
    SECRETS.mkdir(parents=True, exist_ok=True)
    TOKEN.write_text(json.dumps({"refresh_token": tok["refresh_token"], "scope": SCOPE,
                                 "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}),
                     encoding="utf-8")
    print(f"Saved refresh token to {TOKEN} (outside the repo).")


_access: dict = {}


def access_token() -> str:
    if _access.get("exp", 0) > time.time() + 60:
        return _access["tok"]
    if not TOKEN.exists():
        raise DriveError(f"not signed in (no {TOKEN}); run: python -m lolbot.gdrive login")
    c = _client()
    rt = json.loads(TOKEN.read_text(encoding="utf-8"))["refresh_token"]
    try:
        tok = _post(TOKEN_URL, {"refresh_token": rt, "client_id": c["client_id"],
                                "client_secret": c.get("client_secret", ""),
                                "grant_type": "refresh_token"})
    except DriveError as e:
        if "invalid_grant" in str(e):
            raise DriveError("Google sign-in expired or was revoked; run: "
                             "python -m lolbot.gdrive login (see docs/automation_setup.md)")
        raise
    _access.update(tok=tok["access_token"], exp=time.time() + int(tok.get("expires_in", 3600)))
    return _access["tok"]


def _open(url: str, timeout: int = 60, method: str = "GET", body: dict | None = None):
    headers = {"User-Agent": UA, "Authorization": f"Bearer {access_token()}"}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        body = e.read()[:400].decode("utf-8", "replace")
        if "downloadQuotaExceeded" in body:
            raise DriveError("Drive API download quota exceeded for this file (also via the API)")
        raise DriveError(f"Drive API HTTP {e.code}: {body}")


def list_folder(folder_id: str) -> dict[str, dict]:
    """{name: {id, modifiedTime, size, md5Checksum}} for the files in a folder."""
    out, page = {}, None
    while True:
        q = {"q": f"'{folder_id}' in parents and trashed = false", "pageSize": 200,
             "fields": "nextPageToken, files(id, name, modifiedTime, size, md5Checksum)",
             "supportsAllDrives": "true", "includeItemsFromAllDrives": "true"}
        if page:
            q["pageToken"] = page
        with _open(f"{API}/files?" + urllib.parse.urlencode(q)) as r:
            d = json.load(r)
        for f in d.get("files", []):
            out[f["name"]] = f
        page = d.get("nextPageToken")
        if not page:
            return out


def download(file_id: str, dest: Path, md5: str | None = None) -> int:
    """Stream a file to dest via a .part file; verifies the MD5 when Drive gives one."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    h, total = hashlib.md5(), 0
    with _open(f"{API}/files/{file_id}?alt=media&supportsAllDrives=true", timeout=300) as r, \
            open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
            h.update(chunk)
            total += len(chunk)
    if md5 and h.hexdigest() != md5:
        tmp.unlink(missing_ok=True)
        raise DriveError(f"MD5 mismatch for {dest.name}; download discarded")
    return total


def _delete(file_id: str) -> None:
    with _open(f"{API}/files/{file_id}?supportsAllDrives=true", method="DELETE"):
        pass


def sweep_copies() -> int:
    """Delete leftover temporary copies (drive.file only sees files this app created)."""
    q = {"q": f"name contains '{TMP_PREFIX}' and trashed = false", "fields": "files(id, name)",
         "pageSize": 100}
    with _open(f"{API}/files?" + urllib.parse.urlencode(q)) as r:
        files = [f for f in json.load(r).get("files", []) if f["name"].startswith(TMP_PREFIX)]
    for f in files:
        _delete(f["id"])
        print(f"  deleted leftover copy {f['name']}")
    return len(files)


def copy_download(file_id: str, name: str, dest: Path, md5: str | None = None) -> int:
    """Copy the file into the user's Drive, download the copy, delete the copy."""
    body = {"name": f"{TMP_PREFIX}{name}"}
    with _open(f"{API}/files/{file_id}/copy?supportsAllDrives=true&fields=id,md5Checksum,size",
               method="POST", body=body, timeout=300) as r:
        cp = json.load(r)
    try:
        return download(cp["id"], dest, md5 or cp.get("md5Checksum"))
    finally:
        try:
            _delete(cp["id"])
        except DriveError as e:  # swept on the next run
            print(f"  could not delete temporary copy {cp['id']}: {e}", file=sys.stderr)


def main(argv=None) -> int:
    import argparse
    from lolbot.oracles_elixir import FOLDER_ID
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["login", "check"])
    a = ap.parse_args(argv)
    try:
        if a.cmd == "login":
            login()
        files = list_folder(FOLDER_ID)
        for n, f in sorted(files.items()):
            print(f"  {n}  {int(f.get('size', 0)) / 1e6:7.1f} MB  modified {f.get('modifiedTime')}")
        print(f"OK: {len(files)} files visible through the Drive API")
    except DriveError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
