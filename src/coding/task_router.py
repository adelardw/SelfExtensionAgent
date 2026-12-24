"""One local operator, a durable queue and isolated CodingHarness sessions."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import sqlite3
import sys
import uuid
from pathlib import Path

from src.runtime import hitl, run_context
from src.security.sensitive import guard_text

from .control import SessionControl
from .locking import workspace_lease


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
        raise ValueError("invalid identifier")
    return value


def message(text):
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 8000:
        raise ValueError("invalid message")
    guard_text(text)
    return text.strip()


class TaskRouter:
    """Single writer. Never infer authority, a workspace or an execution mode from task text."""

    def __init__(self, directory, projects, worker, *, policy, slots=1, emit=None):
        directory = Path(directory).absolute()
        if not 1 <= slots <= 32 or not projects:
            raise ValueError("invalid size")
        self.roots = {
            identifier(k): Path(p).resolve(strict=True) for k, p in projects.items()
        }
        for p in self.roots.values():
            if (
                not p.is_dir()
                or directory.resolve().is_relative_to(p)
                or p.is_relative_to(directory.resolve())
            ):
                raise ValueError("router state and workspaces must be disjoint")
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if directory.is_symlink() or (
            os.name != "nt"
            and (
                directory.stat().st_mode & 0o077
                or directory.stat().st_uid != os.getuid()
            )
        ):
            raise ValueError("private router directory required")
        directory = directory.resolve()
        self.lease = workspace_lease(directory)
        self.lease.__enter__()
        self.running = {}
        self.worker, self.slots, self.emit = worker, slots, emit
        self.policy = policy
        path = directory / "jobs.sqlite"
        try:
            if path.is_symlink() or any(
                p.is_symlink() for p in directory.glob("jobs.sqlite-*")
            ):
                raise ValueError("unsafe router database")
            fd = os.open(
                path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600
            )
            os.close(fd)
            self.db = sqlite3.connect(path)
            self.db.row_factory = sqlite3.Row
            self.db.executescript("""
            CREATE TABLE IF NOT EXISTS jobs (
              seq INTEGER PRIMARY KEY, id TEXT UNIQUE, project TEXT, scope TEXT, session TEXT,
              task TEXT, state TEXT, started INTEGER DEFAULT 0, answer TEXT DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS queue ON jobs(state,project,seq);
            CREATE TABLE IF NOT EXISTS updates (seq INTEGER PRIMARY KEY, job TEXT, event TEXT, body TEXT, UNIQUE(job,event));
            UPDATE jobs SET state='interrupted' WHERE state IN ('running','pausing','queued');
            """)
        except BaseException:
            self.lease.__exit__(None, None, None)
            raise

    def close(self):
        if self.running:
            raise RuntimeError("drain active jobs first")
        self.db.close()
        self.lease.__exit__(None, None, None)

    def scope(self, key):
        root = self.roots.get(key)
        if not root or root.resolve() != root or not root.is_dir():
            raise ValueError("unknown or redirected project")
        return hashlib.sha256(json.dumps([str(root), self.policy]).encode()).hexdigest()

    def job(self, key):
        row = self.db.execute(
            "SELECT * FROM jobs WHERE id=?", (identifier(key),)
        ).fetchone()
        if not row or self.scope(row["project"]) != row["scope"]:
            raise ValueError("unknown job or changed policy")
        return row

    def change(self, key, state):
        with self.db:
            self.db.execute("UPDATE jobs SET state=? WHERE id=?", (state, key))

    def event(self, data):
        if not isinstance(data, dict):
            raise TypeError("object required")
        op, key = data.get("op"), identifier(data.get("id"))
        fields = {
            "submit": {"text", "project"},
            "refine": {"text", "event"},
            "pause": set(),
            "resume": set(),
            "status": set(),
            "result": set(),
        }
        if (
            not isinstance(op, str)
            or op not in fields
            or set(data) - {"id", "op"} - fields[op]
        ):
            raise ValueError("invalid event")
        if op == "submit":
            project = identifier(data.get("project", "main"))
            task = message(data.get("text"))
            scope = self.scope(project)
            with self.db:
                self.db.execute(
                    "INSERT OR IGNORE INTO jobs(id,project,scope,session,task,state) VALUES(?,?,?,?,?,'queued')",
                    (key, project, scope, "router-" + uuid.uuid4().hex, task),
                )
            row = self.job(key)
            if task != row["task"] or project != row["project"]:
                raise ValueError("id already used")
        row = self.job(key)
        state = row["state"]
        if op == "refine":
            text = message(data.get("text"))
            event = identifier(data.get("event"))
            prior = self.db.execute(
                "SELECT body FROM updates WHERE job=? AND event=?", (key, event)
            ).fetchone()
            if prior and prior[0] != text:
                raise ValueError("conflicting refinement")
            if not prior:
                if state not in {"queued", "running", "paused", "interrupted"}:
                    raise ValueError("not editable")
                with self.db:
                    self.db.execute(
                        "INSERT INTO updates(job,event,body) VALUES(?,?,?)",
                        (key, event, text),
                    )
                if key in self.running:
                    self.running[key][1].post(text, event_id="router-" + event)
        elif op == "pause":
            if state == "running":
                self.change(key, "pausing")
                control = self.running[key][1]
                control.pause = True
                control.interrupt_agent("main")
            elif state == "queued":
                self.change(key, "paused")
        elif op == "resume":
            if state not in {"paused", "interrupted", "failed"}:
                raise ValueError("not resumable")
            self.change(key, "queued")
        row = self.job(key)
        result = {"id": key, "status": row["state"], "project": row["project"]}
        if op == "result":
            result["answer"] = row["answer"]
        return result

    def dispatch(self):
        active = [entry[0] for entry in self.running.values()]
        if len(active) >= self.slots:
            return
        waiting = [
            self.db.execute(
                "SELECT * FROM jobs WHERE state='queued' AND project=? ORDER BY seq LIMIT 1",
                (project,),
            ).fetchone()
            for project in self.roots
        ]
        for row in sorted((r for r in waiting if r), key=lambda r: r["seq"]):
            key = row["id"]
            try:
                self.job(key)
            except ValueError:
                self.change(key, "interrupted")
                continue
            root = self.roots[row["project"]]
            if any(root.is_relative_to(p) or p.is_relative_to(root) for p in active):
                continue
            control = SessionControl()
            with self.db:
                self.db.execute(
                    "UPDATE jobs SET state='running',started=1 WHERE id=?", (key,)
                )
            self.running[key] = (
                root,
                control,
                asyncio.create_task(self.run_one(row, root, control)),
            )
            active.append(root)
            if len(active) >= self.slots:
                break

    async def run_one(self, row, root, control):
        key = row["id"]
        answer = ""
        state = "interrupted"
        try:
            self.job(key)
            # Restore only messages not already durably appended to this session.
            known = set()
            if row["started"]:
                session = hashlib.sha256(row["session"].encode()).hexdigest()[:24]
                folder = root / ".sea" / "coding" / session
                log = folder / "steering.jsonl"
                if (
                    log.resolve() != log
                    or not (folder / "state.json").is_file()
                    or not log.is_file()
                ):
                    raise ValueError("cannot safely replay a missing checkpoint")
                known = {
                    json.loads(s).get("id") for s in log.read_text().splitlines() if s
                }
            for event, text in self.db.execute(
                "SELECT event,body FROM updates WHERE job=? ORDER BY seq", (key,)
            ):
                if "router-" + event not in known and not any(
                    m["id"] == "router-" + event for m in control.history
                ):
                    control.post(text, interrupt=False, event_id="router-" + event)
            response = await self.worker(
                root, row["task"], row["session"], control, bool(row["started"])
            )
            state = response["status"]
            if state not in {"done", "planned", "paused"}:
                state = "failed"
            if control.pending or control.pause:
                state = "paused"
            answer = str(response.get("final_answer", ""))[:32000]
            guard_text(answer)
        except Exception:  # noqa: BLE001 - contain worker failures without leaking request data
            state, answer = "failed", ""
        finally:
            with self.db:
                self.db.execute(
                    "UPDATE jobs SET state=?,answer=? WHERE id=?", (state, answer, key)
                )
            self.running.pop(key)
            if self.emit:
                self.emit({"id": key, "status": state})

    async def drain(self):
        while True:
            self.dispatch()
            if not self.running:
                return
            done, _ = await asyncio.wait(
                [v[2] for v in self.running.values()],
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in done:
                task.result()


async def serve(opts, config):
    from .harness import CodingHarness

    projects = {"main": opts.root}
    for item in opts.router_project:
        alias, sep, path = item.partition("=")
        if not sep or not path or alias in projects:
            raise ValueError("use unique alias=directory")
        projects[alias] = Path(path)
    mode = "plan" if opts.plan else "auto"
    policy = hashlib.sha256(
        json.dumps([config, mode, opts.reasoning], sort_keys=True, default=str).encode()
    ).hexdigest()

    async def worker(root, task, session, control, resume):
        with run_context.request_scope(session, session):
            hitl.set_work_mode(mode)
            return await CodingHarness(root, config=config).run(
                task,
                session_id=session,
                execution=mode,
                reasoning=opts.reasoning,
                resume=resume,
                control=control,
            )

    def emit(row):
        print(json.dumps(row, ensure_ascii=False), flush=True)

    router = TaskRouter(
        opts.router_state,
        projects,
        worker,
        policy=policy,
        slots=opts.router_slots,
        emit=emit,
    )
    pump = None
    try:
        while line := await asyncio.to_thread(sys.stdin.readline):
            try:
                event = json.loads(line)
                if event == {"op": "drain"}:
                    if pump:
                        await pump
                    emit({"status": "idle"})
                    continue
                emit(router.event(event))
                if not pump or pump.done():
                    if pump:
                        pump.result()
                    pump = asyncio.create_task(router.drain())
            except (ValueError, TypeError, RecursionError):
                emit({"status": "rejected"})
    finally:
        if pump:
            await pump
        router.close()
