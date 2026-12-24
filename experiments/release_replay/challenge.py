"""Post-run counterexamples. These cases are never sent to any model."""

import asyncio
import json
from dataclasses import replace
from unittest.mock import patch

from . import adaptive, checks, run, score

PARALLEL = """
# Inspect the actual selected keys, since the return value strips keys.
for attr in ('weight','cost'):
    for price in (.25,2.,5.):
        G=nx.MultiGraph()
        G.add_edge(0,1,key='implicit')
        G.add_edge(0,1,key='explicit',**{attr:price})
        selected=[]
        subgraph=G.edge_subgraph
        def observe(edges):
            edges=list(edges)
            selected.append(edges)
            return subgraph(edges)
        G.edge_subgraph=observe
        list(f(G,[0,1],attr))
        expected='explicit' if price<1 else 'implicit'
        assert selected[0][0][2]==expected
"""
MASKED = """
samples=[{'a':np.int16(3),'b':[1,2]}, {}, {'a':np.int16(-8),'b':[3]}]
out=dict(f(samples))
assert set(out)=={'param_a','param_b'}
assert out['param_a'].dtype==np.dtype(np.int16)
assert out['param_a'].compressed().tolist()==[3,-8]
assert out['param_b'].compressed().tolist()==[[1,2],[3]]
assert out['param_b'].mask.tolist()==[False,True,False]
"""


async def main(root):
    results = []
    for k, test in [("steiner", PARALLEL), ("masked", MASKED)]:
        c = replace(run.CASES[k], public=(test,), hidden=())
        assert not await checks.grade(root, c, c.code(True)[1], fixed=True)
        for model in run.cloud.MODELS:
            for arm in run.ARMS:
                row = score.read(adaptive.ROOT / "c" / f"{model}-{k}-body-{arm}.json")
                if not row["answer"]:
                    continue
                failed = await checks.grade(root, c, row["answer"])
                if failed and failed != {"0": "AssertionError"}:
                    raise RuntimeError(failed)
                results.append(
                    {"task": k, "model": model, "arm": arm, "passed": not failed}
                )
    print(results)
    (adaptive.ROOT / "c" / "challenge.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )


if __name__ == "__main__":
    with checks.runtime() as root, patch.object(checks, "DRIVER", adaptive.DRIVER):
        asyncio.run(main(root))
