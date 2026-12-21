"""Google Drive API (read-only) client for the Oracle's Elixir downloads.

Signs in with the user's own Google account through an OAuth "Desktop app" client the
user created in their own Google Cloud project, with the single scope drive.readonly.
Downloads go through the Drive API instead of the public download link, which avoids
the "Quota exceeded" page the public link often returns. Standard library only.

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
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path

SECRETS = Path(os.environ.get("LOLBOT_SECRETS", Path.home() / ".lolbot"))
CLIENT = SECRETS / "google_client_secret.json"
TOKEN = SECRETS / "google_token.json"
SCOPE = "https://www.googleapis.com/auth/drive.readonly"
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
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            got.update({k: v[0] for k, v in q.items()})
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"lolbot: sign-in received. You can close this tab.")

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    redirect = f"http://127.0.0.1:{srv.server_port}"
    url = AUTH_URL + "?" + urllib.parse.urlencode({
        "client_id": c["client_id"], "redirect_uri": redirect, "response_type": "code",
        "scope": SCOPE, "access_type": "offline", "prompt": "consent", "state": state,
        "code_challenge": challenge, "code_challenge_method": "S256"})
    print("Opening the Google sign-in page. If no browser opens, visit:\n" + url)
    webbrowser.open(url)
    t = threading.Thread(target=srv.handle_request)
    t.start()
    t.join(timeout=300)
    srv.server_close()
    if got.get("state") != state or "code" not in got:
        raise DriveError(f"sign-in failed or timed out: {got.get('error', 'no code received')}")
    tok = _post(TOKEN_URL, {"code": got["code"], "client_id": c["client_id"],
                            "client_secret": c.get("client_secret", ""), "redirect_uri": redirect,
                            "grant_type": "authorization_code", "code_verifier": verifier})
    if "refresh_token" not in tok:
        raise DriveError("Google returned no refresh token; run login again")
    if tok.get("scope") and SCOPE not in tok["scope"].split():
        raise DriveError(f"unexpected scope granted: {tok['scope']}")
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


def _open(url: str, timeout: int = 60):
    req = urllib.request.Request(url, headers={"User-Agent": UA,
                                               "Authorization": f"Bearer {access_token()}"})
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
