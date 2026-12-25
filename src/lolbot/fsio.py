"""Safe file writes for tasks that run side by side: write next to the target, then swap it in, so
a reader never sees a half-written file. On Windows the swap fails while another process has the
old file open; it is retried for up to a minute."""
from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path


def _swap(tmp: Path, dest: Path, wait_s: float = 60) -> None:
    t0 = time.monotonic()
    while True:
        try:
            os.replace(tmp, dest)
            return
        except PermissionError:
            if time.monotonic() - t0 > wait_s:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(0.5)


def write_parquet(df, dest: Path, **kw) -> None:
    tmp = dest.with_name(f"{dest.name}.{os.getpid()}.tmp")
    try:
        df.to_parquet(tmp, index=kw.pop("index", False), **kw)
    except OSError:  # a full disk: don't leave the half-written copy behind
        tmp.unlink(missing_ok=True)
        raise
    _swap(tmp, dest)


def write_json(obj, dest: Path, **kw) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(obj, default=str, **kw), encoding="utf-8")
    except OSError:
        tmp.unlink(missing_ok=True)
        raise
    _swap(tmp, dest)


def read_jsonl(path: Path) -> list[dict]:
    """Rows of a JSON-lines log; a torn last line (task killed while writing) is skipped."""
    out = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def append_jsonl(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    torn = False
    if path.exists() and path.stat().st_size:
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            torn = f.read(1) != b"\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(("\n" if torn else "") + "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


@contextmanager
def only_one(path: Path):
    """Yields True for the first program that asks, False while it is still running. Windows drops the lock if that program is killed."""
    import msvcrt
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as f:
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
