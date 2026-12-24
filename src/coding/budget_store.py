"""One durable aggregate under the workspace writer lease. No prompts or credentials."""

import json
import math
import os
import tempfile


class BudgetStore:
    def __init__(self, path, scope):
        self.path = path
        self.scope = scope
        self.deadline = None

    def validate_path(self):
        if self.path.is_symlink() or self.path.resolve() != self.path:
            raise ValueError("Unsafe budget path")

    def restore(self, budget, control):
        self.validate_path()
        if self.path.stat().st_size > 4096:
            raise ValueError("Invalid budget ledger")
        row = json.loads(self.path.read_text())
        if (
            not isinstance(row, dict)
            or row.get("version") != 1
            or row.get("scope") != self.scope
            or "deadline" not in row
        ):
            raise ValueError("Invalid budget ledger")
        for key in (
            "accounted",
            "pending",
            "estimated",
            "main_calls",
            "aux_calls",
            "overruns",
        ):
            if type(row.get(key)) is not int or row[key] < 0:
                raise ValueError("Invalid budget counters")
        usd = row.get("usd")
        if type(usd) not in (int, float) or not math.isfinite(usd) or usd < 0:
            raise ValueError("Invalid budget spend")
        if row["estimated"] > row["accounted"]:
            raise ValueError("Invalid estimated budget")
        # No other writer can be alive. An interrupted POST may already be billed.
        budget.hydrated = True
        budget.spent = row["accounted"] + row["pending"]
        budget.estimated = row["estimated"] + row["pending"]
        budget.usd = usd
        budget.main_calls = row["main_calls"]
        budget.aux_calls = row["aux_calls"]
        budget.overruns = row["overruns"]
        retained = control.deadline_at
        control.set_deadline(None, row["deadline"])
        if retained is not None:
            control.set_deadline(
                None,
                retained
                if control.deadline_at is None
                else min(retained, control.deadline_at),
            )

    def save(self, budget):
        self.validate_path()
        data = {
            "version": 1,
            "scope": self.scope,
            "deadline": self.deadline,
            "accounted": budget.spent,
            "pending": budget.reserved,
            "estimated": budget.estimated,
            "overruns": budget.overruns,
            "main_calls": budget.main_calls,
            "aux_calls": budget.aux_calls,
            "usd": budget.usd + budget.pending_usd,
        }
        with tempfile.NamedTemporaryFile(
            mode="w", dir=self.path.parent, delete=False
        ) as f:
            try:
                json.dump(data, f, allow_nan=False)
                f.flush()
                os.fsync(f.fileno())
                f.close()
                os.replace(f.name, self.path)
            finally:
                if os.path.exists(f.name):
                    os.unlink(f.name)


def bind(budget, directory, scope, control, *, resume, previous=None, usd_limit=None):
    if scope not in ("run", "session", "project"):
        raise ValueError("budget_scope must be run, session or project")
    if previous and previous != scope:
        raise ValueError("Cannot change budget scope on resume")
    if scope == "run":
        return
    path = (directory.parent if scope == "project" else directory) / "spend.json"
    store = BudgetStore(path, scope)
    store.validate_path()
    if (scope == "project" and path.exists()) or (resume and previous):
        if not path.is_file():
            raise ValueError("Missing budget ledger, cannot resume")
        store.restore(budget, control)
    if usd_limit is not None:
        budget.usd_limit = float(usd_limit)
        if not math.isfinite(budget.usd_limit) or budget.usd_limit < 0:
            raise ValueError("Invalid project cost ceiling")
    store.deadline = control.deadline_at
    budget.store = store
    store.save(budget)
