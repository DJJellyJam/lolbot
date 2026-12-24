"""Encrypted daily copy of the data that can't be downloaded again (docs/backup_proposal.md) to a USB drive. No cloud, no network.

    python -m lolbot.backup setup E:            once, in an ordinary PowerShell window: asks for the passphrase there
    python -m lolbot.backup run                 what the daily update calls: does nothing if not set up or done within 20 hours
    python -m lolbot.backup run --now           copy now
    python -m lolbot.backup test                decrypt the newest copy of every file into a temporary folder and compare
    python -m lolbot.backup restore E: FOLDER   put the newest copies into an empty folder (asks for the passphrase if this laptop's key isn't there)
    python -m lolbot.backup status

The passphrase is typed into a hidden prompt; it is never an argument, never printed, logged or stored. The key made from it is stored in
%USERPROFILE%\\.lolbot, protected by the Windows sign-in (DPAPI). On the drive: lolbot-backup/key.json (salt and a check value, no secret) and one
encrypted file per version, <folder>/<file>/<UTC time>.enc. Nothing under data/ is changed or deleted.
"""
from __future__ import annotations

import argparse
import ctypes
import getpass
import gzip
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile
from ctypes import wintypes
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SECRET = Path(os.environ.get("USERPROFILE", str(Path.home()))) / ".lolbot"
CONFIG, KEY = "backup.json", "backup_key.bin"
STATUS = ROOT / "data" / "status" / "backup.json"
FOLDERS = ("prices", "paper", "status", "props")   # under data/; props holds the lines the user typed in
SKIP = {"status/backup.json", "status/update.lock"}
KEEP, KEEP_RAW = 30, 2                              # versions per file; of a raw price file, which is replaced by its .gz when the day is over
DAILY_H, LATE_D, TEST_D, MIN_LEN = 20, 3, 30, 12
MAGIC = b"LOLB1"
SCRYPT = dict(n=2 ** 17, r=8, p=1)
CHECK = b"lolbot backup key check"


class BackupError(Exception):
    pass


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ------------------------------------------------------------------ key

def make_key(passphrase: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
    return Scrypt(salt=salt, length=32, n=n, r=r, p=p).derive(passphrase.encode("utf-8"))


def _dpapi(data: bytes, protect: bool) -> bytes:
    class Blob(ctypes.Structure):
        _fields_ = [("n", wintypes.DWORD), ("p", ctypes.POINTER(ctypes.c_char))]
    buf = ctypes.create_string_buffer(data, len(data))
    a, b = Blob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char))), Blob()
    f = getattr(ctypes.windll.crypt32, "CryptProtectData" if protect else "CryptUnprotectData")
    if not f(ctypes.byref(a), None, None, None, None, 1, ctypes.byref(b)):
        raise BackupError("Windows can't open the stored backup key (other user or computer?): run setup again")
    try:
        return ctypes.string_at(b.p, b.n)
    finally:
        free = ctypes.windll.kernel32.LocalFree
        free.argtypes = [ctypes.c_void_p]
        free(ctypes.cast(b.p, ctypes.c_void_p))


def seal(key: bytes, name: str, data: bytes) -> bytes:
    """`name` (path and version) is authenticated: a copy renamed to another file's name doesn't open."""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    nonce = os.urandom(12)
    return MAGIC + nonce + AESGCM(key).encrypt(nonce, data, name.encode())


def unseal(key: bytes, name: str, blob: bytes) -> bytes:
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    if blob[:5] != MAGIC:
        raise BackupError(f"{name}: not a backup file")
    try:
        return AESGCM(key).decrypt(blob[5:17], blob[17:], name.encode())
    except InvalidTag:
        raise BackupError(f"{name}: damaged, or the wrong passphrase") from None


def pack(raw: bytes) -> bytes:
    return struct.pack("<32sQ", hashlib.sha256(raw).digest(), len(raw)) + gzip.compress(raw, 6, mtime=0)


def unpack(data: bytes, name: str) -> bytes:
    sha, n = struct.unpack("<32sQ", data[:40])
    raw = gzip.decompress(data[40:])
    if len(raw) != n or hashlib.sha256(raw).digest() != sha:
        raise BackupError(f"{name}: the content doesn't match its checksum")
    return raw


# ------------------------------------------------------------------ drive

def drive_root(text: str) -> Path:
    t = text.strip().rstrip("\\/")
    if len(t) != 2 or t[1] != ":" or not t[0].isalpha():
        raise BackupError("give the drive letter only, for example E:")
    return Path(t.upper() + "\\")


def drive_serial(root: Path) -> str | None:
    """Volume serial number, so that another stick under the same letter isn't written to. None = no drive there."""
    n = wintypes.DWORD()
    return f"{n.value:08X}" if ctypes.windll.kernel32.GetVolumeInformationW(str(root), None, 0, ctypes.byref(n), None, None, None, 0) else None


def check_drive(root: Path) -> str:
    kind = ctypes.windll.kernel32.GetDriveTypeW(str(root))
    if str(root).upper().startswith((os.environ.get("SystemDrive", "C:").upper(), ROOT.drive.upper() or "C:")):
        raise BackupError("that is this laptop's own drive")
    if kind not in (2, 3):  # removable or fixed; not a network or CD drive
        raise BackupError(f"{root} isn't a plugged-in USB drive")
    s = drive_serial(root)
    if s is None:
        raise BackupError(f"{root} can't be read")
    return s


def config() -> dict | None:
    f = SECRET / CONFIG
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def ask(new: bool) -> str:
    if not sys.stdin or not sys.stdin.isatty():
        raise BackupError("the passphrase can only be typed into a real terminal: open PowerShell and run this command there")
    a = getpass.getpass("Passphrase (nothing is shown while you type): ")
    if new:
        if len(a) < MIN_LEN:
            raise BackupError(f"too short: at least {MIN_LEN} characters")
        if getpass.getpass("The same again: ") != a:
            raise BackupError("the two don't match; nothing was set up")
    return a


def open_key(dest: Path, passphrase: str) -> bytes:
    k = json.loads((dest / "key.json").read_text(encoding="utf-8"))
    key = make_key(passphrase, bytes.fromhex(k["salt"]), k["n"], k["r"], k["p"])
    if unseal(key, "key-check", bytes.fromhex(k["check"])) != CHECK:
        raise BackupError("wrong passphrase")
    return key


def new_key(dest: Path, passphrase: str) -> bytes:
    salt = os.urandom(16)
    key = make_key(passphrase, salt, **SCRYPT)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "key.json").write_text(json.dumps(dict(salt=salt.hex(), **SCRYPT, check=seal(key, "key-check", CHECK).hex())), encoding="utf-8")
    (dest / "README.txt").write_text("Encrypted backup of the lolbot price log, paper picks and typed-in player lines. Restore with src/lolbot/backup.py of the project "
                                     "(python -m lolbot.backup restore <drive> <empty folder>) and the passphrase. Don't delete key.json.\n", encoding="utf-8")
    return key


def setup(drive: str, prompt=ask) -> str:
    root = drive_root(drive)
    serial = check_drive(root)
    dest = root / "lolbot-backup"
    old = (dest / "key.json").exists()
    if not old and dest.exists() and any(dest.iterdir()):
        raise BackupError(f"{dest} exists already and isn't a complete backup; look at it first, nothing was changed")
    key = open_key(dest, prompt(False)) if old else new_key(dest, prompt(True))
    SECRET.mkdir(exist_ok=True)
    (SECRET / KEY).write_bytes(_dpapi(key, True))
    (SECRET / CONFIG).write_text(json.dumps(dict(drive=str(root), serial=serial, root=str(ROOT), since=_now().isoformat(timespec="seconds"))), encoding="utf-8")
    return f"set up on {root}{' (existing backup continued)' if old else ''}. Keep the passphrase somewhere other than this laptop: without it the copies can't be opened if the laptop is gone."


# ------------------------------------------------------------------ copy

def sources(data: Path) -> dict[str, Path]:
    out = {p.relative_to(data).as_posix(): p for d in FOLDERS for p in sorted((data / d).rglob("*")) if p.is_file()}
    return {k: p for k, p in out.items() if k not in SKIP and not k.endswith((".tmp", ".part"))}


def versions(dest: Path, rel: str) -> list[Path]:
    return sorted((dest / rel).glob("*.enc"))


def is_raw_price(rel: str) -> bool:
    return rel.startswith("prices/") and rel.endswith(".jsonl")


def copy_one(dest: Path, key: bytes, rel: str, raw: bytes, stamp: str) -> Path:
    """Encrypt, write under a temporary name, read back from the drive, decrypt, compare; only then the final name."""
    f = dest / rel / f"{stamp}.enc"
    name = f"{rel}|{stamp}"
    f.parent.mkdir(parents=True, exist_ok=True)
    t = f.with_suffix(".tmp")
    with open(t, "wb") as o:
        o.write(seal(key, name, pack(raw)))
        o.flush()
        os.fsync(o.fileno())
    if unpack(unseal(key, name, t.read_bytes()), name) != raw:
        raise BackupError(f"{rel}: the copy differs from the original")
    os.replace(t, f)
    return f


def copy(dest: Path, key: bytes, data: Path, seen: dict, now: datetime) -> dict:
    """seen: {file: [size, time, sha]} of the last copies; updated. Only files that changed, or whose copy is gone, are written."""
    stamp, done, size = f"{now:%Y%m%dT%H%M%S}", 0, 0
    src, errors = sources(data), []
    for rel, p in src.items():
        try:
            st = p.stat()
            old = seen.get(rel)
            if old and old[:2] == [st.st_size, st.st_mtime_ns] and versions(dest, rel):
                continue
            raw = p.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            if not (old and old[2] == sha and versions(dest, rel)):
                f = copy_one(dest, key, rel, raw, stamp)
                done, size = done + 1, size + f.stat().st_size
            seen[rel] = [st.st_size, st.st_mtime_ns, sha]
        except FileNotFoundError:
            continue  # a price file was compressed in this moment: its .gz comes next time
        except (OSError, BackupError) as e:
            errors.append(f"{rel}: {e}")
    if not errors:
        prune(dest, src)
    return dict(files=len(src), copied=done, bytes=size, errors=errors)


def prune(dest: Path, src: dict) -> None:
    """Old versions beyond the limit; raw price files once the compressed file of that day has a checked copy. Only files this module wrote."""
    for d in {f.parent for f in dest.rglob("*.enc")}:
        rel = d.relative_to(dest).as_posix()
        v = versions(dest, rel)
        gone = is_raw_price(rel) and rel not in src and versions(dest, rel + ".gz")
        for f in v if gone else v[:-(KEEP_RAW if is_raw_price(rel) else KEEP)]:
            f.unlink()


def newest(dest: Path) -> dict[str, Path]:
    return {d.relative_to(dest).as_posix(): max(d.glob("*.enc")) for d in {f.parent for f in dest.rglob("*.enc")}}


def restore(dest: Path, key: bytes, to: Path) -> tuple[int, list[str]]:
    n, bad = 0, []
    for rel, f in sorted(newest(dest).items()):
        try:
            name = f"{rel}|{f.stem}"
            raw = unpack(unseal(key, name, f.read_bytes()), name)
            (to / rel).parent.mkdir(parents=True, exist_ok=True)
            (to / rel).write_bytes(raw)
            n += 1
        except (OSError, EOFError, ValueError, BackupError) as e:
            bad.append(f"{rel}: {e}")
    return n, bad


def test_restore(dest: Path, key: bytes, seen: dict) -> tuple[int, list[str]]:
    """The newest copy of everything into a temporary folder, compared with the checksums of the originals noted here."""
    with tempfile.TemporaryDirectory(prefix="lolbot-restore-") as t:
        n, bad = restore(dest, key, Path(t))
        have = newest(dest)
        for rel, (_, _, sha) in seen.items():
            f = Path(t) / rel
            if rel not in have:
                if not (is_raw_price(rel) and rel + ".gz" in have):
                    bad.append(f"{rel}: no copy on the drive")
            elif f.exists() and hashlib.sha256(f.read_bytes()).hexdigest() != sha:
                bad.append(f"{rel}: not the last version")
    return n, bad


# ------------------------------------------------------------------ daily run and check

def status() -> dict:
    try:
        return json.loads(STATUS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save(s: dict) -> None:
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    t = STATUS.with_suffix(".tmp")
    t.write_text(json.dumps(s), encoding="utf-8")
    os.replace(t, STATUS)


def run(force: bool = False, test: bool = False) -> int:
    c, s, now = config(), status(), _now()
    if c is None:
        print("backup: not set up")
        return 0
    if Path(c["root"]) != ROOT:  # a rehearsal or another copy of the project
        print("backup: set up for another folder; nothing done")
        return 0
    if not (force or test) and s.get("ok") and now - datetime.fromisoformat(s["ok"]) < timedelta(hours=DAILY_H):
        print(f"backup: done at {s['ok']}")
        return 0
    root = Path(c["drive"])
    if drive_serial(root) != c["serial"]:
        _save({**s, "tried": now.isoformat(timespec="seconds"), "problem": f"the backup drive isn't plugged in at {root}"})
        print("backup: drive not plugged in; tried again at the next update")
        return 1 if force or test else 0
    dest, key = root / "lolbot-backup", _dpapi((SECRET / KEY).read_bytes(), False)
    if (dest / "key.json").exists():
        k = json.loads((dest / "key.json").read_text(encoding="utf-8"))
        unseal(key, "key-check", bytes.fromhex(k["check"]))
    else:
        raise BackupError(f"{dest}/key.json is missing: without it the passphrase can't open the copies. Run setup again")
    seen = s.get("seen", {})
    r = copy(dest, key, ROOT / "data", seen, now)
    s.update(tried=now.isoformat(timespec="seconds"), seen=seen, last=r, problem="; ".join(r["errors"])[:500] or None)
    if not r["errors"]:
        s["ok"] = now.isoformat(timespec="seconds")
    print(f"backup: {r['copied']} of {r['files']} files copied and checked, {r['bytes'] / 1e6:.1f} MB, {len(r['errors'])} errors")
    if test or not s.get("tested") or now - datetime.fromisoformat(s["tested"]) > timedelta(days=TEST_D):
        n, bad = test_restore(dest, key, seen)
        print(f"backup: test restore of {n} files, {len(bad)} problems" + "".join(f"\n  {b}" for b in bad[:10]))
        if bad:
            s["problem"] = f"test restore: {'; '.join(bad)}"[:500]
        else:
            s["tested"] = now.isoformat(timespec="seconds")
    _save(s)
    return int(bool(s["problem"]))


def check(now: datetime | None = None) -> dict:
    """Row for the freshness checks."""
    c, s, now = config(), status(), now or _now()
    if c is None:
        return {"check": "backup", "value": "not set up yet", "ok": True, "level": "info", "note": "waits for the USB drive"}
    age = (now - datetime.fromisoformat(s.get("ok") or c["since"])).total_seconds() / 86400
    return {"check": "backup", "value": f"last good copy {s.get('ok') or 'never'}, last test restore {s.get('tested') or 'never'}", "ok": age <= LATE_D and not (s.get("problem") or "").startswith("test restore"),
            "level": "warn", "note": s.get("problem") or ""}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("setup", "run", "test", "restore", "status"))
    ap.add_argument("args", nargs="*")
    ap.add_argument("--now", action="store_true")
    a = ap.parse_args(argv)
    try:
        if a.what == "setup":
            print(setup(*a.args[:1] or [""]))
            return run(force=True, test=True)
        if a.what in ("run", "test"):
            return run(a.now, a.what == "test")
        if a.what == "status":
            print(json.dumps(check(), indent=1))
            return 0
        if len(a.args) != 2:
            raise BackupError("restore needs the drive and an empty folder")
        dest, to = drive_root(a.args[0]) / "lolbot-backup", Path(a.args[1]).resolve()
        if to.exists() and any(to.iterdir()):
            raise BackupError(f"{to} isn't empty")
        n, bad = restore(dest, open_key(dest, ask(False)), to)
        shutil.copy2(dest / "README.txt", to) if (dest / "README.txt").exists() else None
        print(f"{n} files restored to {to}, {len(bad)} problems" + "".join(f"\n  {b}" for b in bad))
        return int(bool(bad))
    except BackupError as e:
        print("backup:", e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
