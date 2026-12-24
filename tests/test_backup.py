"""Encrypted backup (lolbot.backup), with a temporary folder as the drive. Run: python -m unittest discover tests"""
import contextlib
import io
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from lolbot import backup as B

PASS = "correct horse battery staple"


class Backup(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        r = Path(self.t.name)
        self.root, self.usb, self.sec = r / "project", r / "usb", r / "secret"
        for d in ("prices", "paper", "status"):
            (self.root / "data" / d).mkdir(parents=True)
        self.usb.mkdir()
        self.put("prices/2027-01-01.jsonl.gz", b"\x1f\x8b fake"), self.put("prices/2027-01-02.jsonl", b"row1\n"), self.put("paper/picks.jsonl", b"p1\n")
        self.now = datetime(2027, 1, 2, 14, tzinfo=timezone.utc)
        self.serial = "AAAA0001"
        for p in (mock.patch.object(B, "ROOT", self.root), mock.patch.object(B, "SECRET", self.sec), mock.patch.object(B, "STATUS", self.root / "data/status/backup.json"),
                  mock.patch.object(B, "SCRYPT", dict(n=2 ** 10, r=8, p=1)), mock.patch.object(B, "drive_root", lambda t: self.usb), mock.patch.object(B, "check_drive", lambda r: self.serial),
                  mock.patch.object(B, "drive_serial", lambda r: self.serial), mock.patch.object(B, "_now", lambda: self.now)):
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self.t.cleanup)
        self.dest = self.usb / "lolbot-backup"

    def put(self, rel, raw):
        (self.root / "data" / rel).write_bytes(raw)

    def run_(self, *a, **k):
        with contextlib.redirect_stdout(io.StringIO()) as o:
            code = B.run(*a, **k)
        self.out = o.getvalue()
        return code

    def setup_(self):
        B.setup("E:", lambda new: PASS)

    def restored(self, key=None):
        with tempfile.TemporaryDirectory() as t:
            n, bad = B.restore(self.dest, key or B.open_key(self.dest, PASS), Path(t))
            return {p.relative_to(t).as_posix(): p.read_bytes() for p in Path(t).rglob("*") if p.is_file()}, bad

    def test_copy_and_restore_with_only_the_passphrase(self):
        self.setup_()
        self.assertEqual(self.run_(), 0)
        got, bad = self.restored()
        self.assertEqual((bad, got["paper/picks.jsonl"], got["prices/2027-01-01.jsonl.gz"]), ([], b"p1\n", b"\x1f\x8b fake"))
        self.assertIsNotNone(B.status()["tested"])
        self.assertRaises(B.BackupError, B.open_key, self.dest, "wrong passphrase here")

    def test_nothing_secret_or_readable_is_left_behind(self):
        self.setup_()
        self.run_()
        key = B.open_key(self.dest, PASS)
        for f in [*self.usb.rglob("*"), *self.sec.rglob("*"), *self.root.rglob("*")]:
            if f.is_file():
                b = f.read_bytes()
                self.assertNotIn(PASS.encode(), b)
                self.assertFalse(key in b or key.hex().encode() in b, f)
        self.assertFalse(any(b"row1" in f.read_bytes() for f in self.dest.rglob("*.enc")))
        self.assertNotIn(PASS, self.out)

    def test_the_passphrase_needs_a_terminal(self):
        with mock.patch("sys.stdin", io.StringIO(PASS + "\n")):
            self.assertRaises(B.BackupError, B.ask, True)

    def test_unchanged_files_once_and_old_versions_kept(self):
        self.setup_()
        self.run_()
        for i in range(1, 36):
            self.now += timedelta(days=1)
            self.put("paper/picks.jsonl", b"p1\n" + b"x" * i)
            self.put("prices/2027-01-02.jsonl", b"row1\n" * (i + 1))
            self.assertEqual(self.run_(), 0)
        n = lambda r: len(B.versions(self.dest, r))
        self.assertEqual((n("paper/picks.jsonl"), n("prices/2027-01-01.jsonl.gz"), n("prices/2027-01-02.jsonl")), (B.KEEP, 1, B.KEEP_RAW))
        (self.root / "data/prices/2027-01-02.jsonl").unlink()      # the day is over: compressed
        self.put("prices/2027-01-02.jsonl.gz", b"gz")
        self.now += timedelta(days=1)
        self.run_(test=True)
        self.assertEqual((n("prices/2027-01-02.jsonl"), n("prices/2027-01-02.jsonl.gz"), B.status()["problem"]), (0, 1, None))

    def test_a_file_deleted_here_stays_in_the_backup(self):
        self.setup_()
        self.run_()
        (self.root / "data/paper/picks.jsonl").unlink()
        self.now += timedelta(days=1)
        self.run_()
        self.assertEqual(self.restored()[0]["paper/picks.jsonl"], b"p1\n")

    def test_damage_is_found(self):
        self.setup_()
        self.run_()
        f = B.versions(self.dest, "paper/picks.jsonl")[0]
        b = bytearray(f.read_bytes())
        b[-1] ^= 1
        f.write_bytes(bytes(b))
        self.assertEqual(self.run_(test=True), 1)
        self.assertFalse(B.check()["ok"])
        self.assertTrue(any("damaged" in x for x in self.restored()[1]))

    def test_missing_or_other_drive(self):
        self.assertEqual(self.run_(), 0)                            # not set up: nothing happens
        self.setup_()
        self.run_()
        self.serial = "BBBB0002"
        self.now += timedelta(days=2)
        self.assertEqual(self.run_(), 0)
        self.assertTrue(B.check()["ok"])
        self.now += timedelta(days=2)
        self.run_()
        self.assertFalse(B.check()["ok"])
        self.assertIn("plugged in", B.check()["note"])

    def test_another_copy_of_the_project_never_writes(self):
        self.setup_()
        f = self.sec / B.CONFIG
        f.write_text(json.dumps({**json.loads(f.read_text()), "root": "C:/elsewhere"}))
        self.run_()
        self.assertEqual(list(self.dest.rglob("*.enc")), [])

    def test_a_strange_folder_on_the_drive_is_left_alone(self):
        self.dest.mkdir()
        (self.dest / "photo.jpg").write_bytes(b"x")
        self.assertRaises(B.BackupError, self.setup_)
        self.assertEqual([p.name for p in self.dest.iterdir()], ["photo.jpg"])


class Drive(unittest.TestCase):
    def test_letters(self):
        self.assertEqual(str(B.drive_root("e:")), "E:\\")
        for x in ("", "E", "\\\\server\\x", "C:\\Users"):
            self.assertRaises(B.BackupError, B.drive_root, x)
        self.assertRaises(B.BackupError, B.check_drive, Path("C:\\"))


if __name__ == "__main__":
    unittest.main()
