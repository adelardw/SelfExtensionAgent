"""Offline executable specification of the handoff journal, not a CLI adapter.

Only opaque references supplied by a trusted host. One pre-paid reservation
per entry. No execution, generation, content storage or replay of side effects.
"""

from dataclasses import asdict, dataclass, field

from src.harness.recovery import Journal

STAGES = ("offer", "request", "response", "reaction", "verdict")


@dataclass(frozen=True)
class Event:
    handoff: str
    stage: str
    owner: str
    recipient: str
    obligation: str
    channel: str
    # Tuple of (dependency id, monotonic version) for the claim, contract,
    # artifacts, permissions and verifier required by this handoff.
    inputs: tuple[tuple[str, int], ...]
    ref: str

    def identity(self):
        return (self.owner, self.recipient, self.obligation, self.channel, self.inputs)

    def valid(self, versions):
        return all(versions.get(k) == v for k, v in self.inputs)


@dataclass
class View:
    history: dict[str, list[Event]] = field(default_factory=dict)

    def add(self, event):
        events = self.history.get(event.handoff, [])
        if not all(
            (
                event.handoff,
                event.stage,
                event.owner,
                event.recipient,
                event.obligation,
                event.ref,
                event.channel,
                event.inputs,
            )
        ):
            raise ValueError("incomplete handoff")
        if len(dict(event.inputs)) != len(event.inputs) or any(
            not k or type(v) is not int or v < 1 for k, v in event.inputs
        ):
            raise ValueError("invalid input versions")
        if events and events[0].identity() != event.identity():
            raise ValueError("different request for this handoff")
        if event in events:
            return False
        if len(events) >= len(STAGES) or event.stage != STAGES[len(events)]:
            raise ValueError("out of order or conflicting event")
        self.history.setdefault(event.handoff, []).append(event)
        return True

    def status(self, versions):
        return {
            key: items[-1].stage if items[-1].valid(versions) else "stale"
            for key, items in self.history.items()
        }


def recover(journal: Journal, run_id, contract):
    used, tape, _, done = journal.open(run_id, contract, "handoff-v1", False)
    view = View()
    for row in tape:
        event = Event(**{**row, "inputs": tuple(map(tuple, row["inputs"]))})
        if not view.add(event):
            raise ValueError("duplicate persisted transition")
    return used, tape, done, view


def append(journal, run_id, contract, event, versions, limit, *, reserve_for_close):
    """Fixed test horizon in record units. Lost reservations stay charged."""
    used, tape, done, view = recover(journal, run_id, contract)
    if not view.add(event):
        return False
    if done or not event.valid(versions):
        raise ValueError("stale or closed")
    if not 0 <= reserve_for_close < limit:
        raise ValueError("invalid reserve")
    journal.reserve(run_id, used, limit - reserve_for_close, len(tape))
    journal.commit(run_id, used + 1, tape + [asdict(event)])
    return True
