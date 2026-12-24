import itertools
import unittest

from replay import build, select, study


class ReplayTest(unittest.TestCase):
    def test_all_ternary_lists(self):
        # -1 missing, 0 unresolved, 1 resolved. Independent prefix reference.
        for states in itertools.product((-1, 0, 1), repeat=5):
            absent = sum(1 << i for i, v in enumerate(states) if v == -1)
            live = [i for i in range(5) if states[i] >= 0]
            for b in range(6):
                calls = []

                def query(i):
                    calls.append(i)
                    return states[i]

                actual = select(range(5), absent, b, query)
                hit = next((i for i in live[:b] if states[i]), None)
                fallback = live[b] if b < len(live) else None
                chosen = hit if hit is not None else fallback
                expected = live[:b] if hit is None else live[:live.index(hit) + 1]
                self.assertEqual(calls, expected)
                self.assertEqual(actual, (chosen, 5 if chosen is None else chosen + 1,
                                          len(expected), hit is not None))

    def test_held_out_outcomes_cannot_change_order(self):
        groups = {"a": [(1, 0, 2)], "b": [(2, 0, 1)]}
        for mask in range(4):
            groups["a"] = [(mask, 0, 2)]
            self.assertEqual(study(groups, (0, 1))["folds"]["a"]["order"], (1, 0))

    def test_replay(self):
        for name, union in (("same", 373), ("mixed", 390), ("r2e_pair", 309)):
            curve = build()[name]["summary"]["curve"]
            self.assertEqual(curve[0]["queries"], 0)
            self.assertEqual(curve[-1]["confirmed"], union)
            for row in curve:
                self.assertEqual(row["resolved"] + row["wrong"] + row["abstain"], 500)
