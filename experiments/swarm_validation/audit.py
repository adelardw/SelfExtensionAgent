"""Recompute paired outcomes, executed edges and accounting without network access."""

import asyncio
import copy
import json
from collections import Counter
from math import comb
from unittest.mock import patch

from experiments.decision_trial import score
from experiments.decision_trial.report import proof_counts
from experiments.decision_trial.run import F

from . import adder, choice, crossover, portfolio, projects, return_trial, run, split
from .run import HERE, LIMITS, MODELS, digest
from .tasks import check, replay


def demand(valid, what):
    if not valid:
        raise ValueError(what)


def load(path):
    return json.loads(path.read_text())


def pair(data, left, right, names):
    diffs = [int(data[t, left]["ok"]) - int(data[t, right]["ok"]) for t in names]
    w, l = diffs.count(1), diffs.count(-1)
    n = w + l
    return {
        "wins": w,
        "losses": l,
        "ties": len(diffs) - n,
        "descriptive_sign_p": min(
            1, 2 * sum(comb(n, k) for k in range(min(w, l) + 1)) / 2**n
        ),
    }


def verify_calls(row, model):
    calls = row["calls"]
    demand(len(calls) <= LIMITS["calls"], "calls")
    demand(sum(c["tokens"] for c in calls) <= LIMITS["tokens"], "tokens")
    demand(sum(c["usd"] for c in calls) <= LIMITS["usd"], "cost")
    for c in calls:
        if c["status"] != "ok":
            demand(bool(row["failure"]), "unreported error")
            continue
        name, provider = MODELS[model]
        demand(c["model"] == name and c["provider"].lower() == provider, "endpoint")
        demand(
            c["input"] + c["output"] == c["tokens"]
            and c["output"] <= LIMITS["output"]
            and c["usd"] >= 0,
            "usage",
        )


class Playback:
    def __init__(self, row):
        self.row = row
        self.calls = []

    async def ask(self, messages, tools):
        c = self.row["calls"][len(self.calls)]
        if c["status"] != "ok":
            raise run.Halt
        self.calls.append(c.copy())


async def verify_tape(task, row, prefix, scalar, reserved=False):
    meter = Playback(row)
    tape = []
    answer = None
    with patch.object(portfolio, "GUIDE", choice.GUIDE if scalar else portfolio.GUIDE):
        try:
            solve = split.solve if reserved else portfolio.solve
            answer = await solve(meter, task, row["arm"], tape, prefix)
        except run.Halt:
            demand(bool(row["failure"]), "unexpected halt")
    demand(
        json.loads(json.dumps(tape)) == row["tape"] and answer == row["answer"],
        "branch replay",
    )
    demand(
        meter.calls == row["calls"][: len(meter.calls)]
        and len(meter.calls) + bool(row["failure"]) == len(row["calls"]),
        "prefix or extra call",
    )
    if reserved:
        return {
            "changed": [e["actor"] for e in tape if e["reservation"] is not None],
            "horizontal": sum(bool(e["incoming"]) for e in tape),
            "successive_decisions": sum(bool(e["ancestors"]) for e in tape),
            "terminal_depth": max(
                (len(e["ancestors"]) + 1 for e in tape if e["terminal"]), default=0
            ),
            "invalid": sum(e["choice"] is None for e in tape),
            "prefix_revisits": len(tape) - len({e["prefix"] for e in tape}),
            "duplicate_states": len(tape)
            - len({(e["prefix"], e["size"], e["reservation"]) for e in tape}),
        }
    # Replay with only locally established exclusions. Count a horizontal
    # intervention only if the admissible choices genuinely changed.
    local = [set(), set()]
    affected = []
    for e in row["tape"]:
        lane = e["lane"]
        path = tuple(map(tuple, e["prefix"]))
        _, options = portfolio.frontier(task, path)
        menu = portfolio.menu([m for m in options if path + (m,) not in local[lane]])
        if menu != e["menu"]:
            affected.append(e["actor"])
        if e["dead"]:
            leaf = tuple(map(tuple, e["dead"]))
            final, moves = portfolio.frontier(task, leaf)
            demand(final is None and not moves, "unverified exclusion")
            local[lane].add(leaf)
            portfolio.reduce_dead(task, local[lane])
    return {
        "changed": affected,
        "terminal_depth": max(
            (len(e["up"]) for e in row["tape"] if e["terminal"]), default=0
        ),
        "horizontal": sum(bool(e["received"]) for e in row["tape"]),
        "vertical": sum(e["parent"] not in (None, "main") for e in row["tape"]),
        "invalid": sum(e["choice"] is None for e in row["tape"]),
    }


async def verify_graph(task, row):
    calls = row["calls"]
    if row["arm"] in {"langchain", "deepagents"}:
        solutions = [
            c["starts"] for c in calls if c.get("graded") and replay(task, c["starts"])
        ]
        demand(solutions == ([row["answer"]] if row["ok"] else []), "external verdict")
        return {}
    meter = Playback(row)
    meter.calls = [calls[0].copy()]
    events = []
    c = await run.solve(meter, task, row["arm"], events)
    demand(
        meter.calls == calls and json.loads(json.dumps(events)) == row["events"],
        "routing trace",
    )
    demand(
        (c.actor if c else None) == row["winner"]
        and (json.loads(c.source) if c else None) == row["answer"],
        "returned actor",
    )
    nodes = {}
    counts = Counter()
    for c in calls:
        actor = c["actor"]
        parent = c["parent"]
        if parent:
            demand(parent in nodes and actor not in nodes, "parent")
            demand(nodes[parent]["level"] + 1 == c["level"], "depth")
            counts["depth"] = max(counts["depth"], c["level"])
            for edge, card in c["packet"].get("possible_issues", {}).items():
                if edge in ("peer_evidence", "parent_evidence"):
                    donor = card["actor"]
                    demand(donor in nodes, "nonexistent donor")
                    counts[edge] += 1
                    ancestors = set()
                    cur = parent
                    while cur:
                        ancestors.add(cur)
                        cur = nodes[cur]["parent"]
                    if edge == "peer_evidence":
                        counts[
                            "cross_branch" if donor not in ancestors else "ancestor"
                        ] += 1
                        if donor not in ancestors:
                            if nodes[donor]["parent"] == parent:
                                counts["siblings"] += 1
                            elif nodes[donor]["level"] == c["level"]:
                                counts["peer_between_groups"] += 1
                            else:
                                counts["cross_level_peer"] += 1
        nodes[actor] = c
    for event in events:
        if event["kind"] == "return":
            demand(event["origin"] in nodes, "missing return origin")
            counts["return_to_root"] += 1
            if nodes[event["origin"]]["level"] > 1:
                counts["nested_return"] += 1
    if counts["depth"] >= 2 and counts["cross_branch"] and counts["nested_return"]:
        counts["nested_exchange_and_return"] = 1
        counts["nested_exchange_and_return_solved"] = int(row["ok"])
    return dict(counts)


async def panel(folder):
    spec = load(folder / "plan.json")
    fingerprint = digest(folder / "plan.json")
    full = folder.name == "panel"
    cases = (
        {k: run.build(k)[0] for k in run.SPECS} if full else dict(portfolio.instances())
    )
    reserved = folder == split.OUT
    if reserved:
        cases = dict(split.instances())
    demand(cases == spec["tasks"], "task drift")
    for path, sha in spec.get("hash", {}).items():
        demand(
            path
            in {
                "tasks.py",
                "run.py",
                "cloud.py",
                "portfolio.py",
                "frontier.py",
                "choice.py",
                "split.py",
            }
            and digest(HERE / path) == sha,
            "solver changed",
        )
    if folder == choice.OUT:
        demand(
            spec["protocol"] == digest(HERE / "choice.py")
            and spec["parent"] == digest(portfolio.OUT / "plan.json"),
            "protocol drift",
        )
    if full:
        versions = load(HERE / "versions.json")
        from experiments.collective_runtime.audit import undo
        from src.security.integrity import source_hashes

        previous = undo(source_hashes(), "evidence_flow")
        for path in run.FILES:
            # Accept a reviewed successor only for an exact inventory match.
            name = str(path)
            actual = previous.get(name, digest(path))
            old, new = versions["paths"].get(name, (actual, actual))
            demand(
                actual in (old, new) and spec["files"][path.name] == old,
                "kernel drift",
            )
    demand(
        spec["models"] == json.loads(json.dumps(MODELS)) and spec["limits"] == LIMITS,
        "plan",
    )
    arms = list(run.ARMS if full else portfolio.ARMS)
    if reserved:
        arms = list(split.ARMS)
    demand(arms == spec["arms"], "arm set")
    expected = set()
    results = {}
    cost = []
    for model in MODELS:
        data = {}
        activity = {}
        first = Counter()
        for name, task in cases.items():
            for a in ["prefix", *arms]:
                p = folder / f"{model}-{name}-{a}.json"
                expected.add(p.name)
                r = load(p)
                demand(
                    r["plan"] == fingerprint
                    and (r["model"], r.get("task", r.get("name")), r["arm"])
                    == (model, name, a),
                    "identity",
                )
                verify_calls(r, model)
                if a == "prefix":
                    prefix = r
                    cost.extend(r["calls"])
                    if not full and r["calls"]:
                        demand(r["calls"] == [r["call"]], "root")
                        first["attempted"] += 1
                        first["legal"] += (
                            portfolio.select(
                                r["call"]["starts"], portfolio.expand(task, ())[2]
                            )
                            is not None
                        )
                    continue
                calls = r["calls"]
                own = a in {"langchain", "deepagents", "greedy"}
                if not own:
                    demand(
                        calls[: len(prefix["calls"])] == prefix["calls"],
                        "unequal first state",
                    )
                cost.extend(calls if own else calls[len(prefix["calls"]) :])
                valid = replay(task, r["answer"])
                demand(valid == (not check(task, r["answer"])), "oracle disagreement")
                demand(
                    r["ok"]
                    == bool(
                        valid and not r["failure"] and r["seconds"] <= LIMITS["seconds"]
                    ),
                    "acceptance",
                )
                data[name, a] = r
                activity[name, a] = (
                    await verify_graph(task, r)
                    if full
                    else await verify_tape(
                        task, r, prefix, folder == choice.OUT or reserved, reserved
                    )
                )
        names = list(spec["tasks"])
        extra = [t for t in names if t.startswith("g")]
        totals = {}
        for a in arms:
            rows = [data[t, a] for t in names]
            stats = [activity[t, a] for t in names]
            calls = [c for r in rows for c in r["calls"]]
            totals[a] = {
                "ok": sum(r["ok"] for r in rows),
                "n": len(rows),
                "new": sum(data[t, a]["ok"] for t in extra) if extra else None,
                "calls": len(calls),
                "tokens": sum(c["tokens"] for c in calls),
                "usd": round(sum(c["usd"] for c in calls), 9),
                "failure": {
                    t: data[t, a]["failure"] for t in names if data[t, a]["failure"]
                },
                "activity": dict(
                    sum(
                        (
                            Counter(
                                {
                                    k: v
                                    for k, v in x.items()
                                    if isinstance(v, int)
                                    and k not in ("depth", "terminal_depth")
                                }
                            )
                            for x in stats
                        ),
                        Counter(),
                    )
                ),
                "max_depth": max(
                    x.get("depth", x.get("terminal_depth", 0)) for x in stats
                ),
                "changed_menu": [t for t in names if activity[t, a].get("changed")],
                "changed_and_solved": [
                    t
                    for t in names
                    if activity[t, a].get("changed") and data[t, a]["ok"]
                ],
                "vs_single": pair(data, a, "single", names),
            }
        pairs = (
            [
                ("both", "vertical"),
                ("both", "horizontal"),
                ("auto", "flat"),
                ("auto", "blind"),
                ("auto", "neutral"),
            ]
            if full
            else [
                ("mesh", "tree"),
                ("mesh", "relay"),
                ("relay", "separate"),
                ("tree", "separate"),
                ("adaptive", "mesh"),
                ("adaptive", "greedy"),
            ]
        )
        if reserved:
            pairs = [
                ("split", "duplicate"),
                ("handoff", "single"),
                ("single", "greedy"),
                ("split", "greedy"),
            ]
        results[model] = {
            "first": dict(first),
            "arms": totals,
            "pairs": {f"{a}-{b}": pair(data, a, b, names) for a, b in pairs},
        }
    demand(expected == {p.name for p in folder.glob("*-*.json")}, "unexpected record")
    return {
        "models": results,
        "physical": {
            "calls": len(cost),
            "unknown_usage": sum(c["status"] != "ok" for c in cost),
            "tokens": sum(c["tokens"] for c in cost),
            "usd": round(sum(c["usd"] for c in cost), 9),
        },
    }


def verify_projects():
    root = projects.HERE
    spec = load(root / "manifest.json")
    result = load(root / "score.json")
    demand(spec["runtime"] == load(HERE / "versions.json")["before"], "project version")
    demand(
        spec["scripts"]["projects"] == F((HERE / "projects.py").read_text()),
        "project runner",
    )
    with patch.object(projects.run, "CASES", projects.CASES):
        demand(spec["order"] == projects.run.jobs(), "order")
    for conf in copy.deepcopy(spec["config"]):
        demand(conf["single"]["orchestration"].pop("max_nodes") == 1, "single")
        demand(conf["swarm"]["orchestration"].pop("max_nodes") == 7, "swarm")
        demand(conf["single"] == conf["swarm"], "different budget or tools")
    demand(
        spec["tasks"] == {k: F(vars(c)) for k, c in projects.CASES.items()},
        "case drift",
    )
    rows = []
    initial = {}
    for task, m, a in spec["order"]:
        row = load(root / "runs" / f"{task}-{m}-{a}.json")
        demand(row["usage"]["model"] == projects.MODELS[m][0], "project endpoint")
        demand(
            initial.setdefault(task, row["initial"]) == row["initial"],
            "different release",
        )
        demand(
            all(F(body) == k for k, body in row["candidates"].items()), "file digest"
        )
        rows.append(row)
    with patch.object(projects.run, "MODELS", projects.MODELS):
        summary = [score.measure(r, result["checks"]) for r in rows]
    demand(
        result["rows"] == summary
        and F(rows) == result["input"]
        and score.aggregate(summary) == result["all"],
        "project score",
    )
    return result["all"]


def rtl_panel():
    folder = adder.FOLDER
    db = load(adder.OUT / "networks.json")
    plan = load(folder / "plan.json")
    demand(
        digest(adder.OUT / "networks.json") == plan["source"]
        and digest(HERE / "adder.py") == plan["driver"]
        and digest(HERE / "rtl.py") == db["script"],
        "RTL input",
    )
    demand(
        db["negative_rejected"]
        and all(r["sat"] is True for r in db["results"].values()),
        "proof",
    )
    net = db["results"]
    physical = []
    by_model = {}
    # Expected best depth under exactly eight UNIFORM distinct probes.
    # P(min > d) is the fraction of eight-subsets missing every feasible
    # design of depth <= d. The same ripple baseline is always available.
    random = []
    exact = []
    for cap in adder.CAPS:
        base = adder.result(net, cap, [])
        exact.append(net[str(base["exact"])]["depth"])
        n = len(net) - 1
        random.append(
            round(
                sum(
                    comb(
                        n
                        - sum(
                            v["gates"] <= cap and v["depth"] <= d
                            for k, v in net.items()
                            if k != "0"
                        ),
                        8,
                    )
                    / comb(n, 8)
                    for d in range(base["depth"])
                ),
                4,
            )
        )
    for model in MODELS:
        by_model[model] = {}
        for arm in adder.ARMS:
            edges = Counter()
            failures = {}
            depth = []
            matched = []
            tokens = 0
            for cap in adder.CAPS:
                prefix = load(folder / f"{model}-{cap}-prefix.json")
                row = load(folder / f"{model}-{cap}-{arm}.json")
                demand(
                    row["plan"] == prefix["plan"] == digest(folder / "plan.json"),
                    "rtl plan",
                )
                demand(
                    (row["arm"], row["model"], row["cap"]) == (arm, model, cap),
                    "rtl arm",
                )
                demand(
                    row["calls"][:1] == prefix["calls"]
                    and row["tape"][:1] == prefix["tape"],
                    "rtl prefix",
                )
                verify_calls(row, model)
                demand(row["seconds"] <= LIMITS["seconds"], "time")
                physical.extend(row["calls"][(arm != adder.ARMS[0]) :])
                tokens += sum(c["tokens"] for c in row["calls"])
                tape = []
                for c in row["calls"]:
                    if c["status"] != "ok":
                        break
                    event = adder.step_result(net, cap, arm, tape, c)
                    edges.update(x[1] for x in event["edges"])
                    tape.append(event)
                if row["failure"]:
                    failures[str(cap)] = row["failure"]
                else:
                    demand(len(tape) == 8, "incomplete trial")
                demand(tape == row["tape"], "changed evidence")
                r = adder.result(net, cap, [] if row["failure"] else tape)
                demand(
                    row["result"] == r and r["gates"] <= cap and r["regret"] >= 0,
                    "wrong net",
                )
                depth.append(r["depth"])
                matched.append(r["best"] == r["exact"])
            by_model[model][arm] = {
                "depth": depth,
                "mean": round(sum(depth) / len(depth), 4),
                "depth_optimal": sum(x == y for x, y in zip(depth, exact, strict=True)),
                "joint_optimal": sum(matched),
                "tokens": tokens,
                "edges": dict(edges),
                "failures": failures,
            }
    return {
        "caps": list(adder.CAPS),
        "optimal_depth": exact,
        "random_expected": random,
        "models": by_model,
        "physical": {
            "calls": len(physical),
            "tokens": sum(c["tokens"] for c in physical),
            "usd": round(sum(c["usd"] for c in physical), 9),
            "unknown_usage": sum(c["status"] != "ok" for c in physical),
        },
    }


def return_panel():
    folder = return_trial.OUT
    plan = load(folder / "plan.json")
    net = load(adder.OUT / "networks.json")["results"]
    demand(
        plan["jobs"] == json.loads(json.dumps(return_trial.jobs())), "fork membership"
    )
    demand(
        plan["hash"] == digest(HERE / "return_trial.py")
        and plan["parent"] == digest(adder.FOLDER / "plan.json"),
        "fork version",
    )
    demand(plan["catalogue"] == digest(adder.OUT / "networks.json"), "library")
    for p in adder.FOLDER.glob("*-both.json"):
        demand(plan["states"].get(p.name) == digest(p), "root changed")
    costs = []
    groups = {m: {} for m in MODELS}
    for model, cap, i, arm in return_trial.jobs():
        r = load(folder / f"{model}-{cap}-{i}-{arm}.json")
        demand(
            (r["model"], r["cap"], r["repeat"], r["arm"]) == (model, cap, i, arm)
            and r["plan"] == digest(folder / "plan.json"),
            "identity",
        )
        tape, calls, opts, edges, msg = return_trial.assignment(net, model, cap, arm)
        options = json.loads(msg[-1]["content"])
        other = return_trial.assignment(net, model, cap, "withheld")
        opts2 = json.loads(other[-1][-1]["content"])
        demand(
            opts == other[2]
            and options["choices"] == opts2["choices"]
            and options["cap"] == opts2["cap"]
            and options["baseline"] == opts2["baseline"],
            "menu mismatch",
        )
        demand(
            list(edges) == r["sources"] and bool(edges) == (arm == "returned"),
            "packet mismatch",
        )
        c = r["call"]
        verify_calls({"calls": calls + [c], "failure": r["failure"]}, model)
        demand(r["seconds"] <= LIMITS["seconds"], "time")
        costs.append(c)
        chosen = opts[c["starts"][0]] if c.get("starts") and not r["failure"] else None
        final = adder.result(net, cap, [*tape, {"id": chosen}])
        demand(chosen == r["id"] and final == r["result"], "return verdict")
        state = groups[model].setdefault(
            str(cap),
            {
                "before": adder.result(net, cap, tape)["depth"],
                "withheld": [],
                "returned": [],
            },
        )
        state[arm].append(final["depth"])
    for states in groups.values():
        for state in states.values():
            state["gain"] = round(
                (sum(state["withheld"]) - sum(state["returned"]))
                / return_trial.REPEATS,
                4,
            )
    return {
        "by_state": groups,
        "physical": {
            "calls": len(costs),
            "tokens": sum(c["tokens"] for c in costs),
            "unknown_usage": sum(c["status"] != "ok" for c in costs),
            "usd": round(sum(c["usd"] for c in costs), 9),
        },
    }


def crossed():
    folder = crossover.OUT
    plan = load(folder / "plan.json")
    demand(
        plan["parent"] == digest(return_trial.OUT / "plan.json")
        and plan["jobs"] == json.loads(json.dumps(crossover.jobs())),
        "crossed states",
    )
    for path in (
        "cloud.py",
        "choice.py",
        "adder.py",
        "crossover.py",
        "return_trial.py",
    ):
        demand(digest(HERE / path) == plan["drivers"][path], "crossed driver")
    net = load(adder.OUT / "networks.json")["results"]
    costs = []
    groups = {m: {} for m in MODELS}
    failures = {}
    for s, c, m, i, a in crossover.jobs():
        r = load(folder / f"{s}-{c}-{m}-{i}-{a}.json")
        demand(
            (r["origin"], r["cap"], r["model"], r["repeat"], r["arm"])
            == (s, c, m, i, a)
            and r["plan"] == digest(folder / "plan.json"),
            "crossed id",
        )
        tape, opts, _msg = crossover.context(net, s, c, a)
        demand(opts == crossover.context(net, s, c, "none")[1], "choice set")
        call = r["call"]
        verify_calls({"calls": [call], "failure": r["failure"]}, m)
        costs.append(call)
        if r["failure"]:
            failures[f"{s}-{c}-{m}-{i}-{a}"] = r["failure"]
        chosen = (
            opts[call["starts"][0]] if call.get("starts") and not r["failure"] else None
        )
        final = adder.result(net, c, [*tape, {"id": chosen}])
        demand(chosen == r["id"] and final == r["result"], "crossed verdict")
        state = groups[m].setdefault(f"{s}-{c}", {k: [] for k in crossover.CHANNELS})
        state[a].append(final["depth"])
    means = {
        m: {
            a: round(
                sum(sum(row[a]) for row in states.values())
                / (len(states) * crossover.REPEATS),
                4,
            )
            for a in crossover.CHANNELS
        }
        for m, states in groups.items()
    }
    return {
        "by_recipient": groups,
        "mean_depth": means,
        "failures": failures,
        "physical": {
            "calls": len(costs),
            "tokens": sum(c["tokens"] for c in costs),
            "unknown_usage": sum(c["status"] != "ok" for c in costs),
            "usd": round(sum(c["usd"] for c in costs), 9),
        },
    }


def lean_lists():
    plan = load(HERE / "lists/plan.json")
    demand(
        plan["script"] == digest(HERE / "list_trial.py")
        and plan["kernel"] == load(HERE / "versions.json")["after"],
        "list sources",
    )
    records = load(HERE / "lists/lean-results.json")
    demand(
        {r["module"]: r["name"] for r in records}
        == {k: v[0] for k, v in plan["tasks"].items()}
        and len(records) == len(plan["tasks"]),
        "list coverage",
    )
    return proof_counts(HERE / "lists/lean-results.json")


async def audit():
    from . import gene_audit

    result = {
        "genes": gene_audit.audit(),
        **{
            p.name: await panel(p)
            for p in (HERE / "panel", portfolio.OUT, choice.OUT, split.OUT)
        },
        "rtl": rtl_panel(),
        "return": return_panel(),
        "crossed": crossed(),
        "projects": verify_projects(),
        "lean": proof_counts(HERE / "lean-results.json"),
        "lists": lean_lists(),
    }

    costs = [
        result[arm]["physical"]
        for arm in (
            "panel",
            "portfolio",
            "choice",
            "split",
            "rtl",
            "return",
            "crossed",
            "genes",
        )
    ]
    costs.extend(result["projects"][k] for k in ("single", "swarm"))
    result["physical"] = {
        k: round(sum(r.get(k, 0) for r in costs), 9)
        for k in ("calls", "tokens", "usd", "unknown_usage")
    }
    return result


if __name__ == "__main__":
    print(json.dumps(asyncio.run(audit()), sort_keys=True, indent=2))
