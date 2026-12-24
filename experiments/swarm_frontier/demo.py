"""A conditional two-service migration. These are stipulated costs, not measurements."""

import json
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path

from .solve import Action, Interface, check, frontier, synthesize

HERE = Path(__file__).parent
FEATURES = frozenset({"delegate", "peer", "relay", "recover"})


@dataclass(frozen=True)
class State:
    worlds: tuple[tuple[int, int, int], ...]
    team: bool = False
    scan: bool = False
    directory: bool = False
    routed: bool = False
    timed_out: bool = False
    stalled: bool = False


def migration(remote=3, outage=False, message=1):
    """The migration must choose the codec of the active storage shard."""

    def answers(s):
        codecs = {w[1 + w[0]] for w in s.worlds}
        return frozenset(map(str, codecs)) if len(codecs) == 1 else frozenset()

    def menu(s):
        result = []

        def action(name, price, needs, **changes):
            result.append(
                Action(name, price, frozenset(needs), {"ok": replace(s, **changes)})
            )

        def read(name, price, field, **changes):
            values = {field(w) for w in s.worlds}
            outcomes = {
                str(v): replace(
                    s, worlds=tuple(w for w in s.worlds if field(w) == v), **changes
                )
                for v in sorted(values)
            }
            result.append(Action(name, price, frozenset(), outcomes))

        if not s.directory:
            read("root-directory", remote, lambda w: w[0], directory=True)
        for i in (0, 1):
            if len({w[i + 1] for w in s.worlds}) > 1:
                read(f"root-read-{i}", remote, lambda w, i=i: w[i + 1])
        if not s.team:
            action("create-pair", 1, {"delegate"}, team=True)
        else:
            if not s.scan:
                # The local directory read updates a worker's private register.
                # Root receives the same acknowledgement in all worlds.
                action("private-scan", 1, set(), scan=True)
            if s.scan and not s.directory:
                read("publish-directory", 1, lambda w: w[0], directory=True)
            if not s.routed:
                if s.scan:
                    action("direct-message", message, {"peer"}, routed=True)
                if s.directory:
                    action("via-owner", 1, {"relay"}, routed=True)
            elif s.stalled:
                action("restore-worker", 1, {"recover"}, stalled=False)
            else:
                read("return-codec", 1, lambda w: w[1 + w[0]])
                # One possible visible outage, followed by reliable service.
                if outage and not s.timed_out:
                    result[-1].outcomes["timeout"] = replace(
                        s, timed_out=True, stalled=True
                    )
        return tuple(result)

    return Interface(State(tuple(product((0, 1), repeat=3))), FEATURES, answers, menu)


def report():
    trials = {}
    for name, args in [
        ("default", {}),
        ("cheaper_root", {"remote": 2}),
        ("costly_peer", {"message": 3}),
        ("one_outage", {"outage": True, "remote": 4}),
    ]:
        game = migration(**args)
        trials[name] = {
            str(b): [sorted(pool) for pool in frontier(game, b)] for b in range(9)
        }
    examples = {}
    for name, pool, b, fail in [
        ("direct", {"delegate", "peer"}, 4, False),
        ("no_peer", {"delegate", "relay"}, 4, False),
        ("relay", {"delegate", "relay"}, 5, False),
        ("solo", set(), 6, False),
        ("restored", {"delegate", "peer", "recover"}, 6, True),
        ("handover", {"delegate"}, 7, True),
    ]:
        game = migration(outage=fail, remote=4 if fail else 3)
        cert = synthesize(game, frozenset(pool), b)
        if not check(game, frozenset(pool), b, cert):
            raise AssertionError(name)
        examples[name] = {
            "budget": b,
            "pool": sorted(pool),
            "outage": fail,
            "remote": 4 if fail else 3,
            "certificate": asdict(cert),
        }
    return {"frontiers": trials, "certificates": examples}


if __name__ == "__main__":
    result = report()
    print(json.dumps(result["frontiers"], indent=1))
    (HERE / "results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
