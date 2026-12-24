"""Differential checks against small exhaustive problems and fixed input hashes."""

import json
import unittest
from hashlib import sha256
from itertools import combinations_with_replacement, product
from pathlib import Path

if __package__:
    from . import pruning, replay, search
else:
    import pruning
    import replay
    import search

HERE = Path(__file__).resolve().parent


class Feedback(unittest.TestCase):
    def test_protocol_locks(self):
        for stem in ("protocol", "search_protocol", "pruning_protocol"):
            digest, name = (HERE / (stem + ".sha256")).read_text().split()
            self.assertEqual(digest, sha256((HERE / name).read_bytes()).hexdigest())

    def test_oracle_and_fit(self):
        # Exhaust all deterministic responses for three actions and two signal values.
        for masks in product(range(8), repeat=3):
            rows = [(0, masks[0], 3), (1, masks[1], 1), (1, masks[2], 2)]
            bounds = replay.ceilings(rows, range(3))
            self.assertEqual(
                bounds["best_signal"],
                max(replay.score(rows, p) for p in product(range(3), repeat=2)),
            )
            self.assertEqual(
                bounds["best_oracle_bit"],
                max(
                    replay.score([(s, r[1], r[2]) for s, r in zip(bits, rows)], p)
                    for bits in product(range(2), repeat=3)
                    for p in product(range(3), repeat=2)
                ),
            )
        self.assertEqual(replay.fit([(0, 2, 4)], range(3)), ((1, 1), (1, 1)))

    def test_held_out_outcomes_never_train_their_fold(self):
        template = {
            "names": ["A", "B", "C"],
            "groups": {"u": [[2, 0, 9], [4, 1, 7]], "v": [[2, 1, 12]]},
        }
        old = replay.external(template, 0)["folds"]["v"]
        template["groups"]["v"] = [[4, 1, 12]]
        new = replay.external(template, 0)["folds"]["v"]
        self.assertEqual(old["table"], new["table"])
        self.assertEqual(old["base"], new["base"])
        self.assertNotEqual(old["fixed"], new["fixed"])

    def test_external_replay(self):
        inputs = json.loads((HERE / "inputs.json").read_text())
        result = replay.evaluate(inputs)
        self.assertEqual(result, json.loads((HERE / "results.json").read_text()))
        for group in result["external"].values():
            for record in group:
                self.assertEqual(
                    record["wins"] - record["losses"],
                    record["lookup"] - record["fixed"],
                )
                self.assertEqual(record["calls"], 1000 - record["first_pass"])
                self.assertEqual(record["tasks"], 500)

    def test_threshold_matches_enumeration(self):
        for deltas in product((-1, 0, 1), repeat=4):
            rows = [
                (5, i, 0, [(int(d < 0),), (int(d > 0),)]) for i, d in enumerate(deltas)
            ]
            _, (cut, lo, hi) = search.fit(rows)
            val = sum(
                d * (hi if cut is not None and i >= cut else lo)
                for i, d in enumerate(deltas)
            )
            best = max(
                sum(d * (a if i < t else b) for i, d in enumerate(deltas))
                for t, a, b in product(range(5), range(2), range(2))
            )
            self.assertEqual(val, best)

    def test_sets(self):
        def key(spec):
            return spec["capacity"], tuple(sorted(spec["weights"]))

        signatures = [key(s) for _, s in search.tasks()] + [
            key(s) for s in pruning.fresh()
        ]
        self.assertEqual(len(signatures), 2800)
        self.assertEqual(len(set(signatures)), 2800)

    def test_suffix_and_exact_search(self):
        for n in range(2, 7):
            for weights in combinations_with_replacement(range(1, 5), n):
                possible = {
                    sum(v for v, keep in zip(weights, bits) if keep)
                    for bits in product((False, True), repeat=n)
                }
                self.assertEqual(
                    pruning.suffixes(weights)[0], sum(1 << i for i in possible)
                )
                if sum(weights) % 2:
                    continue
                cap = sum(weights) // 2
                spec = {"capacity": cap, "weights": weights, "bins": 2}
                for mode in pruning.MODES:
                    answers = [
                        ans
                        for _, _, ans in pruning.steps(spec, mode)
                        if ans is not None
                    ]
                    self.assertEqual(bool(answers), cap in possible)
                    for answer in answers:
                        self.assertEqual(search.consume(spec, [answer], 1), (1, 1))
        with self.assertRaises(ValueError):
            list(
                pruning.steps({"weights": [1, 2], "bins": 2, "capacity": 3}, "changed")
            )

    def test_observer_budget(self):
        for n in (6, 7):
            spec = {"weights": [1] * (3 * n), "bins": n, "capacity": 3}
            self.assertFalse(pruning.run_one(spec, "all", True)["solved"])
            self.assertTrue(pruning.run_one(spec, "changed", True)["solved"])
        self.assertEqual(search.consume({}, iter([]), 4), (0, 0))
        self.assertEqual(search.exact(0, 0), 1)

    def test_reproduce(self):
        self.assertEqual(search.run(), json.loads((HERE / "search.json").read_text()))
        self.assertEqual(
            pruning.evaluate(), json.loads((HERE / "pruning.json").read_text())
        )
