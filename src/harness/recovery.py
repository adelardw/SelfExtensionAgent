"""Transactional replay for pure proposal and verification callbacks only.

Each DB belongs to a trusted caller. Do not put credentials, private prompts
or mutable external side effects in the journal. Keep the store outside worktrees.
"""

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path


def encode(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


class TransientFailure(Exception):
    """Explicitly retryable, idempotent work. Never use for permission errors."""


class Journal:
    """Single writer per run, independent runs can share one database."""

    def __init__(self, path):
        path = Path(path)
        if path.is_symlink() or path.parent.is_symlink():
            raise ValueError("unsafe journal")
        path.touch(mode=0o600, exist_ok=True)
        self.path = path
        with self.transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS runs(
                id TEXT PRIMARY KEY, contract TEXT NOT NULL, used INTEGER NOT NULL,
                steps INTEGER NOT NULL, policy TEXT NOT NULL, done INTEGER NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS steps(
                run TEXT NOT NULL, seq INTEGER NOT NULL, receipt TEXT NOT NULL, PRIMARY KEY(run,seq))""")
            db.execute("""CREATE TABLE IF NOT EXISTS experiences(
                id INTEGER PRIMARY KEY, namespace TEXT NOT NULL, payload TEXT NOT NULL)""")
            db.execute(
                "CREATE INDEX IF NOT EXISTS memory_space ON experiences(namespace,id)"
            )
            db.execute("""CREATE TABLE IF NOT EXISTS lessons(
                scope TEXT PRIMARY KEY, wins INTEGER NOT NULL, losses INTEGER NOT NULL)""")

    @contextmanager
    def transaction(self):
        db = sqlite3.connect(self.path, isolation_level=None)
        try:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        finally:
            db.close()

    def open(self, run_id, contract, family, learn, *, space=None):
        if not run_id or not family:
            raise ValueError("run and compatibility namespace required")
        with self.transaction() as db:
            row = db.execute(
                "SELECT contract,used,steps,policy,done FROM runs WHERE id=?", (run_id,)
            ).fetchone()
            if row:
                if row[0] != contract:
                    raise ValueError("resume contract mismatch")
                tape = [
                    json.loads(val)
                    for (val,) in db.execute(
                        "SELECT receipt FROM steps WHERE run=? ORDER BY seq", (run_id,)
                    )
                ]
                if len(tape) != row[2]:
                    raise ValueError("incomplete replay")
                return row[1], tape, json.loads(row[3]), bool(row[4])
            policy = {}
            if space:
                policy["memory"] = [
                    json.loads(payload)
                    for (payload,) in db.execute(
                        "SELECT payload FROM experiences WHERE namespace=? ORDER BY id DESC LIMIT 256",
                        (space,),
                    )
                ][::-1]
            if learn:
                prefix = fingerprint(family) + "/"
                policy = {
                    k[len(prefix) :]: [w, l]
                    for k, w, l in db.execute(
                        "SELECT scope,wins,losses FROM lessons WHERE scope LIKE ?",
                        (prefix + "%",),
                    )
                }
            db.execute(
                "INSERT INTO runs VALUES (?,?,0,0,?,0)",
                (run_id, contract, encode(policy)),
            )
            return 0, [], policy, False

    def reserve(self, run_id, used, limit, steps):
        with self.transaction() as db:
            changed = db.execute(
                "UPDATE runs SET used=used+1 WHERE id=? AND used=? AND used<? AND done=0 AND steps=?",
                (run_id, used, limit, steps),
            )
            if changed.rowcount != 1:
                raise RuntimeError("stale writer or exhausted budget")

    def commit(self, run_id, used, tape, *, done=False, credits=(), experiences=()):
        with self.transaction() as db:
            changed = db.execute(
                "UPDATE runs SET steps=steps+1, done=? WHERE id=? AND used=? AND done=0 AND steps=?",
                (int(done), run_id, used, len(tape) - 1),
            )
            if changed.rowcount != 1:
                raise RuntimeError("stale writer")
            db.execute(
                "INSERT INTO steps VALUES (?,?,?)",
                (run_id, len(tape), encode(tape[-1])),
            )
            for space, record in experiences:
                db.execute(
                    "INSERT INTO experiences(namespace,payload) VALUES (?,?)",
                    (space, encode(record)),
                )
            for key, win in credits:
                db.execute(
                    """INSERT INTO lessons VALUES (?,?,?)
                  ON CONFLICT(scope) DO UPDATE SET wins=wins+excluded.wins,
                  losses=losses+excluded.losses""",
                    (key, int(win), int(not win)),
                )
