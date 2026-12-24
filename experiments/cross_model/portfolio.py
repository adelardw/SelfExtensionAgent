"""A bounded observer for the experimental Swarm. No benchmark or model IDs."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from src.harness.memory import Interface, Memory
from src.harness.recovery import Journal, fingerprint
from src.harness.swarm import Issue, Swarm


@dataclass(frozen=True)
class Evidence:
    ok: bool
    witness: str = ""
    value: float | None = None


def choose(refs, evidence):
    valid = [r for r in refs if evidence[r].ok]
    if not valid:
        return None
    # Prefer agreement on a numeric result to a lone rewrite. Never count a
    # failed proposal as a vote. On ties retain the last public-valid edit.
    votes = [evidence[r].value for r in valid]
    for r in valid:
        v = evidence[r].value
        if v is not None and votes.count(v) > len(valid) // 2:
            return r
    return valid[-1]


def solve(contract, propose, check, arm):
    """propose(role, packet, effort) returns source. check never sees labels."""
    if arm not in {"solo", "fixed", "adaptive"}:
        raise ValueError(arm)
    adaptive = arm == "adaptive"
    axes = ("draft", "peer", "merge") if arm != "solo" else ("draft",)
    store = {}
    evidence = {}
    trace = []
    refs = []

    def verify(state):
        if not refs:
            return Issue(("draft",), "draft")
        if len(refs) == 3:
            return True if choose(refs, evidence) else None
        last = evidence[refs[-1]]
        if arm == "solo":
            return Issue(("draft",), "review")
        if adaptive and not last.ok and state["peer"] == "empty":
            # The observer gives a signed public failure only to its owner.
            return Issue(
                ("draft",), "repair" + str(len(refs)), counterexample=last.witness
            )
        if adaptive and last.ok and contract["tests"]:
            return True
        if len(refs) == 1:
            return Issue(("peer",), "independent")
        if state["peer"] == "empty":
            return Issue(("peer",), "independent")
        first = evidence[refs[0]]
        if (
            adaptive
            and first.ok
            and last.ok
            and (
                refs[0] == refs[-1]
                or (first.value is not None and first.value == last.value)
            )
        ):
            return True
        return Issue(("merge",), "integrate", needs=("draft", "peer"))

    def worker(t):
        role = t.evidence.rstrip("0123456789")
        effort = "high" if role in {"integrate", "repair"} else "low"
        packet = []
        for axis, ref in t.context:
            if ref == "empty":
                continue
            e = evidence[ref]
            packet.append(
                {"source": store[ref][:2400], "failure": e.witness, "value": e.value}
            )
        if t.memory.avoid:
            role = "repair"
        source = propose(role, packet, effort)
        ref = fingerprint(source)
        store[ref] = source
        if ref not in evidence:
            evidence[ref] = check(source)
        trace.append(
            {
                "actor": t.actor,
                "role": role,
                "effort": effort,
                "reads": len(packet),
                "negative": len(t.memory.avoid),
                "public": evidence[ref].ok,
            }
        )
        refs.append(ref)
        return ref

    with TemporaryDirectory() as d:
        version = fingerprint(contract)
        memory = Memory(
            "public-v1",
            {
                k: Interface(version, needs=("draft", "peer") if k == "merge" else ())
                for k in axes
            },
        )
        swarm = Swarm(
            dict.fromkeys(axes, "empty"),
            budget=7,
            policy="adaptive" if adaptive else "fixed",
            family=version,
            contract=version,
            run_id=arm,
            journal=Journal(Path(d) / "journal"),
            memory=memory if adaptive else None,
        )
        result = swarm.solve(verify, worker)
    pick = choose(refs, evidence) if result else None
    return {
        "trace": trace,
        "selected": refs.index(pick) if pick else None,
        "vetoes": sum(event[0] == "rejected" for event in swarm.events),
    }
