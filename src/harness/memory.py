"""Small, verifier-owned memories for Swarm. No raw model output in recall."""

import re
from collections import Counter
from dataclasses import dataclass

from src.security.sensitive import guard_text

from .recovery import encode, fingerprint


@dataclass(frozen=True)
class Interface:
    """Trusted compatibility boundary. Include every read dependency."""

    version: str
    needs: tuple[str, ...] = ()
    facts: tuple[str, ...] = ()


@dataclass(frozen=True)
class Memory:
    verifier: str
    interfaces: dict[str, Interface]
    available: frozenset[str] = frozenset()
    negative: bool = True
    reuse: bool = True
    max_bytes: int = 1024

    def validate(self, names):
        if not self.verifier or self.interfaces.keys() != set(names):
            raise ValueError("versioned interfaces required")
        if not 128 <= self.max_bytes <= 4096:
            raise ValueError("memory packet limit")
        for k, spec in self.interfaces.items():
            if not spec.version or not set(spec.needs) <= set(names) - {k}:
                raise ValueError("invalid dependencies")
            if len(spec.facts) > 12 or any(
                not re.fullmatch(r"[a-z0-9._-]{1,48}", f) for f in spec.facts
            ):
                raise ValueError("use short fact identifiers")

    def identity(self):
        return [
            self.verifier,
            {k: [v.version, v.needs, v.facts] for k, v in self.interfaces.items()},
            sorted(self.available),
            self.negative,
            self.reuse,
            self.max_bytes,
        ]


@dataclass(frozen=True)
class Recall:
    # Each field has a distinct consumer. Artifact IDs must be resolved locally.
    episode: tuple[str, ...] = ()
    facts: tuple[str, ...] = ()
    procedure: str = ""
    team_size: int = 0
    partners: tuple[str, ...] = ()
    avoid: tuple[str, ...] = ()
    artifact: str = ""


class Experience:
    """One view pinned at run start. Only committed verdicts extend the view."""

    def __init__(self, spec, family, owners, grants):
        self.spec = spec
        self.owners = owners
        self.space = fingerprint(
            [
                "v1",
                family,
                spec.verifier,
                owners,
                None if grants is None else {k: sorted(v) for k, v in grants.items()},
            ]
        )
        self.rows = []
        self.steps = {}
        self.last = {}

    def key(self, k, state):
        spec = self.spec.interfaces[k]
        return fingerprint(
            [
                self.space,
                k,
                spec.version,
                spec.facts,
                [
                    (dep, self.spec.interfaces[dep].version, state[dep])
                    for dep in spec.needs
                ],
            ]
        )

    def proposed(self, t, ref):
        self.steps.setdefault(t.target, []).append(t.mode)
        if ref:
            self.last[t.target] = (
                self.steps[t.target][-2]
                if t.mode == "review" and len(self.steps[t.target]) > 1
                else t.mode,
                t.team,
                ref,
                dict(t.context),
            )

    def capture(self, state, issue):
        """An Issue without a trusted counterexample gives no negative signal."""
        if issue is not None:
            if not issue.counterexample:
                return []
            guard_text(issue.counterexample)
            if len(issue.counterexample.encode()) > 256:
                raise ValueError("counterexample too large")
            if len(issue.scope) > 1 and self.spec.negative:
                if any(
                    k not in self.spec.interfaces
                    or not set(self.spec.interfaces[k].needs)
                    <= set(issue.scope + issue.needs)
                    for k in issue.scope
                ):
                    return []
                if not set(issue.scope + issue.needs) <= set(state) or not any(
                    k in self.last and self.last[k][2] == state[k] for k in issue.scope
                ):
                    return []
                return [
                    {
                        "key": self.joint_key(issue, state),
                        "ok": False,
                        "ref": fingerprint([state[k] for k in issue.scope]),
                        "witness": issue.counterexample,
                    }
                ]
        records = []
        for k in issue.scope if issue else self.last:
            if k not in self.last:
                continue
            mode, team, ref, inputs = self.last[k]
            spec = self.spec.interfaces[k]
            # Do not reward or blame a component if its inputs changed, or
            # credit an individual for a multi-owner failure without attribution.
            if ref != state[k] or any(inputs.get(d) != state[d] for d in spec.needs):
                continue
            if issue and (len(issue.scope) != 1 or set(issue.needs) != set(spec.needs)):
                continue
            ok = issue is None
            if not ok and not self.spec.negative:
                continue
            records.append(
                {
                    "key": self.key(k, state),
                    "episode": self.steps[k][-4:],
                    "facts": spec.facts,
                    "mode": mode,
                    "width": len(team),
                    "team": team,
                    "ref": ref if ok else fingerprint(ref),
                    "ok": ok,
                    "witness": "" if ok else issue.counterexample,
                }
            )
        return records

    def joint_key(self, issue, state):
        return fingerprint(
            [
                "group",
                self.space,
                issue.scope,
                issue.needs,
                [
                    (k, self.spec.interfaces[k].version, self.spec.interfaces[k].facts)
                    for k in issue.scope + issue.needs
                ],
                [state[k] for k in issue.needs],
            ]
        )

    def joint(self, issue, state):
        if len(issue.scope) < 2 or not self.spec.negative:
            return []
        if not set(issue.scope + issue.needs) <= set(state):
            return []
        key = self.joint_key(issue, state)
        return [r for r in self.rows if r["key"] == key]

    def veto(self, k, state, answer):
        if not self.spec.negative:
            return False
        key = self.key(k, state)
        rejected = fingerprint(answer)
        return any(
            not r["ok"] and r["key"] == key and r["ref"] == rejected for r in self.rows
        )

    def recall(self, k, state, width, joint=()):
        key = self.key(k, state)
        rows = [
            r for r in self.rows if r["key"] == key and (r["ok"] or self.spec.negative)
        ]
        if not rows:
            small = Recall(avoid=(joint[-1]["witness"],)) if joint else Recall()
            return (
                small
                if len(encode(small.__dict__).encode()) <= self.spec.max_bytes
                else Recall()
            )
        # Most recent 16 observations. Counterexamples veto identical artifact
        # reuse even when a prior public check once accepted it.
        rejected = {r["ref"] for r in rows if not r["ok"]}
        avoid = tuple(
            dict.fromkeys(
                r["witness"] for r in reversed(rows + list(joint)) if not r["ok"]
            )
        )[:2]
        recent = rows[-16:]
        accepted = [
            r for r in recent if r["ok"] and fingerprint(r["ref"]) not in rejected
        ]
        scores = Counter()
        for r in recent:
            if r["width"] == width:
                if r["ok"] and fingerprint(r["ref"]) not in rejected:
                    scores[r["mode"]] += 1
                elif not r["ok"]:
                    scores[r["mode"]] -= 2
        # Heuristic: at least two net wins and no tie. No calibration claim.
        modes = sorted(scores, key=scores.get, reverse=True)
        mode = (
            modes[0]
            if modes
            and scores[modes[0]]
            > max(1, max((scores[m] for m in modes[1:]), default=0))
            else ""
        )
        artifact = next(
            (
                r["ref"]
                for r in reversed(accepted)
                if self.spec.reuse and r["ref"] in self.spec.available
            ),
            "",
        )
        best = accepted[-1] if accepted else rows[-1]
        packet = Recall(
            tuple(best["episode"]),
            tuple(best["facts"]),
            mode,
            best["width"],
            tuple(best["team"]),
            avoid,
            artifact,
        )
        if len(encode(packet.__dict__).encode()) <= self.spec.max_bytes:
            return packet
        # Preserve a whole counterexample or abstain. Never truncate a constraint.
        small = Recall(avoid=avoid[:1])
        return (
            small
            if len(encode(small.__dict__).encode()) <= self.spec.max_bytes
            else Recall()
        )
