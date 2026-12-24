"""Cross-check the two additive task oracles without any generated solution."""

import itertools
import json

import networkx as nx
from starlette.datastructures import QueryParams

from .extensions import reference


def main():
    cyclic = reference("networkx")
    edges = list(itertools.product(range(3), repeat=2))
    n = 0
    for flags in itertools.product((False, True), repeat=len(edges)):
        active = list(itertools.compress(edges, flags))
        graph = nx.DiGraph()
        graph.add_edges_from(active)
        nodes = {v for cycle in nx.simple_cycles(graph) for v in cycle}
        assert sorted(nodes) == cyclic(active)
        n += 1
    duplicates = reference("starlette")
    m = 0
    for length in range(5):
        for terms in itertools.product(
            ("a", "a=1", "%61=2", "x+y", "x%20y=3", "=empty", ""), repeat=length
        ):
            text = "&".join(terms)
            q = QueryParams(text)
            assert duplicates(text) == sorted(k for k in q if len(q.getlist(k)) > 1)
            m += 1
    print(json.dumps({"graphs": n, "queries": m}))


if __name__ == "__main__":
    main()
