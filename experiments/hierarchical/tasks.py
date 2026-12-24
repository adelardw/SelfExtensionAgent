"""Three-module maintenance tasks. Keep oracle and hidden checks host-side."""

_SNAPSHOT = {
    "normkey": """def normkey(raw):
    parts = (part.strip() for part in raw.split('/'))
    return '/'.join(part.casefold() for part in parts if part and part != '.')
""",
    "newer": """def newer(left, right):
    if left[1] != right[1]:
        return left if left[1] > right[1] else right
    return left if left[2] >= right[2] else right
""",
    "materialize": """from normkey import normkey
from newer import newer


def materialize(rows):
    winners = {}
    for row in rows:
        key = normkey(row[0])
        if not key:
            continue
        if key in winners:
            row = newer(winners[key], row)
        winners[key] = row
    return {key: row[3] for key, row in winners.items() if row[3] is not None}
""",
}

_THRESHOLD = {
    "tally": """def tally(rows, cut):
    tp = fp = fn = 0
    for score, label, weight in rows:
        if score >= cut:
            if label:
                tp += weight
            else:
                fp += weight
        elif label:
            fn += weight
    return tp, fp, fn
""",
    "fmeasure": """def fmeasure(counts, beta):
    tp, fp, fn = counts
    b = beta ** 2
    numerator = (1 + b) * tp
    denominator = numerator + b * fn + fp
    return numerator / denominator if denominator else 0.0
""",
    "pickcut": """from tally import tally
from fmeasure import fmeasure


def pickcut(rows, cuts, beta):
    data = list(rows)
    best = None
    for cut in cuts:
        quality = fmeasure(tally(data, cut), beta)
        if best is None or quality > best[1] or (quality == best[1] and cut > best[0]):
            best = (cut, quality)
    return best
""",
}


def _seeds(modules, mutations):
    assert modules.keys() == mutations.keys()
    result = {}
    for name, changes in mutations.items():
        text = modules[name]
        for old, new in changes:
            assert text.count(old) == 1
            text = text.replace(old, new)
        result[name] = text
    return result


_SNAPSHOT_FAULTS = {
    "normkey": (("part.casefold()", "part.lower()"), ("part != '.'", "part != '..'")),
    "newer": (
        ("left[1] > right[1]", "left[1] < right[1]"),
        ("left[2] >=", "left[2] >"),
    ),
    "materialize": (
        ("if not key:", "if not row[0]:"),
        ("if row[3] is not None", "if row[3]"),
    ),
}

_THRESHOLD_FAULTS = {
    "tally": (("score >= cut", "score > cut"), ("fp += weight", "fp += 1")),
    "fmeasure": (("beta ** 2", "beta"), ("else 0.0", "else 1.0")),
    "pickcut": (
        ("data = list(rows)", "data = rows"),
        ("cut > best[0]", "cut < best[0]"),
    ),
}

CASES = {
    "snapshot": {
        "task": (
            "Repair a snapshot builder for an unordered stream of (path, timestamp, sequence, value) tuples. "
            "In normkey.py normkey(raw) splits on /, strips each part, drops empty and literal . parts, "
            "casefolds and rejoins with /. Keep .. literal. In newer.py newer(left, right) returns the row "
            "with greatest integer (timestamp, sequence), left on exact tie. In materialize.py materialize(rows) "
            "must use both helpers and return a dict of normalized nonempty keys to winning values, "
            "first on ties. A winning None deletes a key. Preserve all other values, including falsy ones. "
            "Inputs may be single-pass iterators. Preserve imports and signatures."
        ),
        "modules": {
            "normkey": [
                "from normkey import normkey\nassert normkey(' /Ab// C /') == 'ab/c'",
                "from normkey import normkey\nassert normkey('A/./../b') == 'a/../b'",
                "from normkey import normkey\nassert normkey('Straße') == 'strasse'",
                "from normkey import normkey\nassert normkey(' / /') == ''",
            ],
            "newer": [
                "from newer import newer\nassert newer(('a', 2, 1, 0), ('a', 1, 9, 1))[3] == 0",
                "from newer import newer\nassert newer(('x', 4, 3, 5), ('x', 4, 3, 6))[3] == 5",
                "from newer import newer\nassert newer(('b', 1, 0, 'v'), ('b', 1, 1, None))[3] is None",
            ],
            "materialize": [
                "from materialize import materialize\nassert materialize(iter([])) == {}",
                "from materialize import materialize\nassert materialize([(' / ', 1, 0, 7)]) == {}",
                "from materialize import materialize\nassert materialize([('A', 1, 1, 0)]) == {'a': 0}",
                "from materialize import materialize\nassert materialize([('X', 5, 0, None), ('x', 4, 1, 1)]) == {}",
            ],
        },
        "hidden": """from itertools import product
from random import Random
from normkey import normkey
from newer import newer
from materialize import materialize

rng = Random(73109)
aliases = {
    ' Σ /ς': 'σ/σ', '/σ/Σ/': 'σ/σ', ' ./ ./ ': '', '/': '',
    'A/../ b ': 'a/../b', 'a//../B': 'a/../b', 'ß': 'ss', ' SS ': 'ss',
    ' ./X': 'x', 'x': 'x', '0': '0', '...': '...',
}
for raw, key in aliases.items():
    assert normkey(raw) == key and normkey(key) == key
for t, u, v, w in product((-10, 0, 6), repeat=4):
    a, b = ('k', t, u, None), ('k', v, w, 'b')
    assert newer(a, b) == max((a, b), key=lambda r: r[1:3])
for size in range(90):
    rows = [(rng.choice(tuple(aliases)), rng.randrange(-2, 3), rng.randrange(-1, 2),
             rng.choice((None, 0, '', False, 'v', 17, [1]))) for _ in range(size)]
    expected = {}
    for key in set(aliases.values()) - {''}:
        group = [r for r in rows if aliases[r[0]] == key]
        if group:
            val = max(group, key=lambda r: r[1:3])[3]
            if val is not None:
                expected[key] = val
    got = materialize(iter(rows))
    assert got == expected
    assert all(type(got[k]) is type(v) for k, v in expected.items())
""",
        "oracle": _SNAPSHOT,
        "seeds": _seeds(_SNAPSHOT, _SNAPSHOT_FAULTS),
    },
    "threshold": {
        "task": (
            "Repair weighted binary threshold selection. Rows are (score, label, weight) with finite scores, "
            "binary labels and nonnegative integer weights. In tally.py tally(rows, cut) returns weighted "
            "(TP, FP, FN) using score >= cut. In fmeasure.py fmeasure(counts, beta) computes F-beta "
            "for positive beta: (1+b)*TP / ((1+b)*TP+b*FN+FP), b=beta squared. Return zero for 0/0. "
            "In pickcut.py pickcut(rows, cuts, beta) uses both helpers to return (cut, F-beta) maximizing "
            "F-beta, breaking ties in favor of the largest cut. Return None for no cuts. Both rows and "
            "cuts may be single-pass iterators. Preserve imports and signatures."
        ),
        "modules": {
            "tally": [
                "from tally import tally\nassert tally([(3, 1, 4)], 3) == (4, 0, 0)",
                "from tally import tally\nassert tally([(7, 0, 5)], 1) == (0, 5, 0)",
                "from tally import tally\nassert tally(iter([(1, 1, 2), (0, 0, 7)]), 4) == (0, 0, 2)",
            ],
            "fmeasure": [
                "from fmeasure import fmeasure\nassert fmeasure((0, 0, 0), 1) == 0",
                "from fmeasure import fmeasure\nassert abs(fmeasure((2, 1, 3), 2) - 10/23) < 1e-12",
                "from fmeasure import fmeasure\nassert fmeasure((3, 0, 0), 1) == 1",
            ],
            "pickcut": [
                "from pickcut import pickcut\nassert pickcut([], [], 1) is None",
                "from pickcut import pickcut\nassert pickcut([], [2, 3, 0], 1) == (3, 0)",
                "from pickcut import pickcut\nassert pickcut(iter([(3, 1, 1)]), [5, 2], 1) == (2, 1)",
                "from pickcut import pickcut\nassert pickcut([(2, 1, 1), (1, 0, 1)], [1, 2], 1) == (2, 1)",
            ],
        },
        "hidden": """from fractions import Fraction
from random import Random
from tally import tally
from fmeasure import fmeasure
from pickcut import pickcut

assert fmeasure((0, 0, 0), 0.5) == 0
assert pickcut(iter([(2, 1, 0)]), iter([1, 2, 4]), 2) == (4, 0)
rng = Random(31177)
for n in range(55):
    rows = [(rng.randrange(-5, 6)/2, rng.randint(0, 1), rng.randrange(5)) for _ in range(n)]
    cuts = [rng.randrange(-7, 8)/2 for _ in range(n % 13)]
    expanded = [(s, y) for s, y, w in rows for _ in range(w)]
    for beta in (0.5, 1, 2, 4):
        options = []
        for cut in cuts:
            predicted = {i for i, (s, y) in enumerate(expanded) if s >= cut}
            positive = {i for i, (_, y) in enumerate(expanded) if y}
            counts = (len(predicted & positive), len(predicted - positive), len(positive - predicted))
            assert tally(iter(rows), cut) == counts
            b = Fraction(beta) ** 2
            denom = len(predicted) + b * len(positive)
            quality = (1+b)*counts[0]/denom if denom else Fraction(0)
            assert abs(fmeasure(counts, beta) - float(quality)) < 1e-12
            options.append((quality, cut))
        result = pickcut(iter(rows), iter(cuts), beta)
        if not options:
            assert result is None
        else:
            score, limit = max(options)
            assert isinstance(result, tuple) and len(result) == 2
            assert result[0] == limit and abs(result[1] - float(score)) < 1e-12
""",
        "oracle": _THRESHOLD,
        "seeds": _seeds(_THRESHOLD, _THRESHOLD_FAULTS),
    },
}
