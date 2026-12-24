"""Independent differential checks. Run with python -m unittest inside this folder."""

import itertools
import json
import unittest
from pathlib import Path

if __package__:
    from . import audit, bounds, scaling
else:
    import audit
    import bounds
    import scaling

HERE = Path(__file__).resolve().parent


class ExactAudit(unittest.TestCase):
    def test_all_partial_transcripts(self):
        splits = list(audit.partitions())
        self.assertEqual(len(set(splits)), 15)
        for split in splits:
            outcomes = [audit.delta(split, i) for i in audit.ROWS]
            for mask in audit.ROWS:
                for hits in audit.ROWS:
                    if hits & mask != hits:
                        continue
                    rows = [r for r in audit.ROWS if r & mask == hits]
                    values = {outcomes[r] for r in rows}
                    verdict, choices = audit.state(split, mask, hits)
                    self.assertEqual(
                        verdict, next(iter(values)) if len(values) == 1 else None
                    )
                    self.assertEqual(
                        choices,
                        tuple(
                            q
                            for q in audit.BITS
                            if not q & mask
                            and any(outcomes[i] != outcomes[i ^ q] for i in rows)
                        ),
                    )

    def test_minimum_witnesses(self):
        for split in audit.partitions():
            for i in audit.ROWS:
                exact = min(
                    mask.bit_count()
                    for mask in audit.ROWS
                    if all(
                        audit.delta(split, i) == audit.delta(split, j)
                        for j in audit.ROWS
                        if j & mask == i & mask
                    )
                )
                self.assertEqual(audit.certificate(split, i), exact)

    def test_bellman_matches_all_trees(self):
        split = 1, 6, 24
        self.assertEqual(bounds.fixed_vectors(), [v for _, v in audit.orders(split)])
        for histogram in [
            [int(i == 3) for i in audit.ROWS],
            [bounds.WITNESS.get(i, 0) for i in audit.ROWS],
            [1 + (i * 19 + 3) % 17 for i in audit.ROWS],
        ]:
            cost, policy = audit.tree(split, histogram)
            self.assertEqual(cost, min(audit.dot(histogram, v) for v in bounds.trees()))
            self.assertEqual(
                cost,
                audit.dot(histogram, [audit.run(split, i, policy) for i in audit.ROWS]),
            )

    def test_certificates_and_corruption(self):
        mixes = json.loads((HERE / "mixtures.json").read_text())
        a, f = bounds.trees(), bounds.fixed_vectors()
        bounds.check(a, f, mixes)
        for bad in ([], [[0, 0]], [[1, 120]], [[1, -1]], [[1, 0.0]], [[1, 119]]):
            with self.assertRaises(ValueError):
                bounds.check(a, f, [bad] + mixes[1:])

    def test_folds(self):
        expected = json.loads((HERE / "results.json").read_text())
        for name, input_ in json.loads((HERE / "histograms.json").read_text()).items():
            result = audit.evaluate(input_["histograms"])
            self.assertEqual(expected[name], result)
            totals = result["totals"]
            self.assertEqual(totals["comparisons"], result["tasks"] * 15)
            self.assertEqual(
                totals["saved"] + totals["tie"] + totals["lost"], totals["comparisons"]
            )
        with self.assertRaises(ValueError):
            audit.evaluate({"only": [1] * 32})

    def test_scaling(self):
        self.assertEqual(
            json.loads((HERE / "scaling.json").read_text()), scaling.table()
        )
        for g, m in itertools.product((2, 3, 4), (2, 3, 5)):
            row = scaling.simulate("blocks", g, m)
            self.assertEqual(2 * row["fixed_optimum"], (row["n"] + g) * m**g)
            self.assertEqual(2 * row["adaptive_feasible"], g * (m + 1) * m**g)
            self.assertLessEqual(
                m ** (g - 1) * row["adaptive_feasible"],
                2 * g * row["final_group_rank_floor"],
            )
        for m in range(2, 8):
            row = scaling.simulate("side", 2, m)
            self.assertEqual(2 * row["fixed_optimum"], (2**m + 3) * 2**m)
            self.assertEqual(row["adaptive_feasible"], (m + 2) * 2**m)


if __name__ == "__main__":
    unittest.main()
