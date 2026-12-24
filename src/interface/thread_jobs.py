"""One serial lane per coding thread. Never restart an interrupted task implicitly."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from copy import deepcopy
from pathlib import Path

from . import chat_store


def job(text):
    return {"id": uuid.uuid4().hex[:12], "text": text}


class Jobs:
    def __init__(self, tid, inp):
        self.tid, self.uid = tid, inp.user_id
        root = str(
            Path(
                inp.workspace or os.getenv("AGENT_PROJECT_ROOT") or Path.cwd()
            ).resolve()
        )
        self.scope = hashlib.sha256(
            json.dumps([root, inp.execution, inp.reasoning]).encode()
        ).hexdigest()
        self.version, self.state = chat_store.load_jobs(tid, self.uid)

    def commit(self, state):
        self.version = chat_store.save_jobs(self.tid, self.uid, self.version, state)
        self.state = state

    def begin(self, inp):
        normal = " ".join(inp.query.casefold().split()).rstrip(".!?")
        if not (self.state and self.state.get("current")) and normal in {
            "покажи очередь",
            "что в очереди",
            "очередь",
            "show queue",
            "отмени очередь",
            "очисти очередь",
            "cancel queue",
            "продолжи очередь",
        }:
            return "В этой беседе нет ожидающих задач."
        if self.state and self.state.get("current"):
            if normal in {"отмени очередь", "очисти очередь", "cancel queue"}:
                self.commit({})
                return "Очередь снята с исполнения. Файлы проекта сохранены."
            if self.scope != self.state["scope"]:
                return "В этой беседе осталась задача с другими настройками проекта. Верните прежние настройки или напишите «отмени очередь»."
            if normal in {"покажи очередь", "что в очереди", "очередь", "show queue"}:
                return self.status()
            if not inp.resume and normal not in {
                "продолжай",
                "продолжи",
                "возобнови",
                "продолжи очередь",
                "resume",
            }:
                return (
                    self.status()
                    + " Новое сообщение не передано. Напишите «продолжи очередь» или «отмени очередь»."
                )
            # An interrupted external action cannot safely be retried from scratch.
            if self.state.get("ready") or not inp.resume or normal in {
                "продолжай",
                "продолжи",
                "возобнови",
                "продолжи очередь",
                "resume",
            }:
                inp.query = self.state["current"]["text"]
            inp.resume = not self.state.get("ready", False)
            self.commit(self.state)
        else:
            current = job(inp.query)
            if inp.resume:
                current["id"] = (self.state or {}).get("last", "")
            self.commit({"scope": self.scope, "current": current, "queue": []})
        return None

    @property
    def session(self):
        suffix = self.state["current"]["id"]
        return self.uid + ":" + self.tid + (":" + suffix if suffix else "")

    def cards(self):
        return [{"id": j["id"], "goal": j["text"][:150]} for j in self.state["queue"]]

    def status(self):
        rows = [self.state["current"], *self.state["queue"]]
        return "Текущая задача и очередь по порядку — " + " · ".join(
            j["id"] + " " + j["text"][:100] for j in rows
        )

    def edit(self, changes):
        state = deepcopy(self.state)
        queue = state["queue"]
        receipts = []
        for action, target, text in changes:
            if action == "enqueue":
                if len(queue) >= 8 or not text.strip() or text.rstrip().endswith("?"):
                    raise ValueError(
                        "Нужно отдельное поручение и свободное место в очереди."
                    )
                row = job(text.strip())
                queue.append(row)
                receipts.append(
                    f"Задача {row['id']} в очереди. Запуск после успеха предыдущей, с отдельным контекстом и новым лимитом."
                )
                continue
            row = next((j for j in queue if j["id"] == target), None)
            if not row:
                raise ValueError("Такой ожидающей задачи нет.")
            if action == "amend" and len(row["text"]) + len(text) < 8000:
                row["text"] += "\n" + text
                receipts.append(f"Задача {target} уточнена.")
            elif action == "drop":
                queue.remove(row)
                receipts.append(f"Задача {target} снята с очереди.")
            elif action == "prioritize":
                queue.remove(row)
                queue.insert(0, row)
                receipts.append(f"Задача {target} будет следующей.")
            else:
                raise ValueError("Изменение не поддерживается.")
        self.commit(state)
        return receipts

    def claim(self):
        """Fence a queued start immediately before entering the harness."""
        if self.state.get("ready"):
            self.commit({**self.state, "ready": False})

    def finish(self, success):
        if not success:
            return None
        state = deepcopy(self.state)
        state["last"] = state["current"]["id"]
        state["current"] = state["queue"].pop(0) if state["queue"] else None
        state["ready"] = state["current"] is not None
        self.commit(state)
        return state["current"]
