"""Download Oracle's Elixir yearly LoL esports match data (game-level CSVs).

Oracle's Elixir publishes one CSV per year in a public Google Drive folder
(linked from https://oracleselixir.com/tools/downloads). This script lists that
folder, finds the requested years and downloads them to data/oracles_elixir/.

Two routes, tried in order:
  1. the Google Drive API signed in with the user's own account (see lolbot.gdrive and
     docs/automation_setup.md): copy the file into the user's Drive, download the copy,
     delete it; if copying fails, download the original directly. Skips files whose MD5
     is unchanged.
  2. the public download link (often blocked by "Quota exceeded").
A failed download never touches the existing CSV.

Usage:
    python -m lolbot.oracles_elixir                 # 2024 2025 2026
    python -m lolbot.oracles_elixir 2026            # refresh only 2026
    python -m lolbot.oracles_elixir 2027 --public   # skip the Drive API route
"""
from __future__ import annotations

import argparse
import hashlib
import html
import re
import sys
import urllib.request
from pathlib import Path

FOLDER_ID = "1gLSw0RLjBbtaNy0dgnGQDAZOHIgCe-HH"
FOLDER_URL = f"https://drive.google.com/embeddedfolderview?id={FOLDER_ID}"
DOWNLOAD_URL = "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"
UA = {"User-Agent": "lolbot-research/0.1"}

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "oracles_elixir"

ENTRY_RE = re.compile(
    r'href="https://drive\.google\.com/file/d/([\w-]+)/[^"]*"[^>]*>.*?'
    r'<div class="flip-entry-title">([^<]+)</div>',
    re.S,
)


def canonical(year: int) -> str:
    return f"{year}_LoL_esports_match_data_from_OraclesElixir.csv"


def find_year(names, year: int) -> str | None:
    """The folder's file for `year`: the usual name, else the one CSV that starts with the year and
    says match data (OE starts a new file each January; its spelling may differ)."""
    names = list(names)
    if canonical(year) in names:
        return canonical(year)
    c = [n for n in names if re.match(rf"{year}\D", n) and re.search(r"match.?data", n, re.I) and n.lower().endswith(".csv")]
    if len(c) > 1:
        print(f"{year}: several candidate files, none used: {c}", file=sys.stderr)
    return c[0] if len(c) == 1 else None


def list_files() -> dict[str, str]:
    """Return {filename: drive_file_id} for the public OE folder."""
    req = urllib.request.Request(FOLDER_URL, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        page = r.read().decode("utf-8", "replace")
    return {html.unescape(name).strip(): fid for fid, name in ENTRY_RE.findall(page)}


def download(file_id: str, dest: Path) -> int:
    """Stream a Drive file to dest (via a .part file). Returns bytes written."""
    req = urllib.request.Request(DOWNLOAD_URL.format(id=file_id), headers=UA)
    tmp = dest.with_suffix(dest.suffix + ".part")
    total = 0
    with urllib.request.urlopen(req, timeout=120) as r:
        ctype = r.headers.get("Content-Type", "")
        if "text/html" in ctype:
            page = r.read(20000).decode("utf-8", "replace")
            if "Quota exceeded" in page:
                raise RuntimeError(
                    "Google Drive download quota exceeded for this file (too many downloads "
                    "recently). Retry later (can take up to 24h), or download it in a browser "
                    f"from https://drive.google.com/file/d/{file_id}/view and save it to {dest}")
            raise RuntimeError(f"Drive returned an HTML page instead of the file ({ctype})")
        with open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                total += len(chunk)
                print(f"\r  {total / 1e6:8.1f} MB", end="", flush=True)
    print()
    with open(tmp, "rb") as f:
        head = f.read(200).decode("utf-8", "replace")
    if "gameid" not in head:
        tmp.unlink()
        raise RuntimeError(f"Downloaded file does not look like an OE CSV: {head[:80]!r}")
    tmp.replace(dest)
    return total


def _check_csv(path: Path) -> None:
    with open(path, "rb") as f:
        head = f.read(200).decode("utf-8", "replace")
    if "gameid" not in head:
        path.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file does not look like an OE CSV: {head[:80]!r}")


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def via_api(years: list[int]) -> list[int]:
    """Download through the Drive API; returns the years that still need the public route."""
    from lolbot import gdrive
    try:
        files = gdrive.list_folder(FOLDER_ID)
        gdrive.sweep_copies()
    except gdrive.DriveError as e:
        print(f"Drive API unavailable: {e}", file=sys.stderr)
        return years
    left = []
    for year in years:
        name = canonical(year)  # always saved under the usual name: lolbot.data reads that pattern
        f, dest = files.get(find_year(files, year)), OUT_DIR / name
        if not f:
            print(f"{year}: not in the folder (API)", file=sys.stderr)
            left.append(year)
            continue
        if dest.exists() and f.get("md5Checksum") and _md5(dest) == f["md5Checksum"]:
            print(f"{year}: unchanged (modified {f.get('modifiedTime')})")
            continue
        try:
            try:
                n = gdrive.copy_download(f["id"], name, dest, f.get("md5Checksum"))
                how = "copy in your Drive"
            except gdrive.DriveError as e:
                print(f"{year}: copy route failed ({e}); trying a direct API download", file=sys.stderr)
                n = gdrive.download(f["id"], dest, f.get("md5Checksum"))
                how = "direct"
            tmp = dest.with_suffix(dest.suffix + ".part")
            _check_csv(tmp)
            tmp.replace(dest)
            print(f"{year}: saved {n / 1e6:.1f} MB via Drive API ({how}; modified {f.get('modifiedTime')})")
        except (gdrive.DriveError, RuntimeError, OSError) as e:
            print(f"{year}: Drive API download failed: {e}", file=sys.stderr)
            left.append(year)
    return left


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("years", nargs="*", type=int, default=[2024, 2025, 2026])
    ap.add_argument("--public", action="store_true", help="only use the public download link")
    args = ap.parse_args(argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    years = args.years if args.public else via_api(args.years)
    if not years:
        return 0
    try:
        files = list_files()
    except OSError as e:
        print(f"Could not reach the public Drive folder: {e}", file=sys.stderr)
        return 1
    if not files:
        print("Could not list the Oracle's Elixir Drive folder (layout may have changed).", file=sys.stderr)
        return 1
    args.years = years

    failed = 0
    for year in args.years:
        name, found = canonical(year), find_year(files, year)
        if found is None:
            print(f"{year}: not found in folder", file=sys.stderr)
            failed += 1
            continue
        print(f"{year}: downloading {name}")
        try:
            n = download(files[found], OUT_DIR / name)
            print(f"{year}: saved {n / 1e6:.1f} MB -> {OUT_DIR / name}")
        except Exception as e:  # keep going with other years
            print(f"{year}: FAILED: {e}", file=sys.stderr)
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
