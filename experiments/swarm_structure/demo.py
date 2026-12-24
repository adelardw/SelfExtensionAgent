"""Public constraints. No labels from the archive and no model calls."""

from .online import Issue, Swarm


def verify(x):
    if x["format"] != "1":
        return Issue(("format",), "use-v1")
    if x["writer"] != x["reader"]:
        return Issue(("writer", "reader"), "codec-mismatch", ("format",))
    if x["reader"] != x["index"]:
        return Issue(("reader", "index"), "index-mismatch")
    if x["client"] != x["index"]:
        return Issue(("client",), "check-client", ("index",))
    return True


def worker(t):
    x = dict(t.context)
    if t.evidence == "use-v1":
        return "1"
    if t.evidence == "codec-mismatch":
        # Parallel local fixes copy the peer and oscillate. A group convention
        # on retry breaks symmetry using the external format version.
        if t.mode == "repair":
            return x["reader" if t.target == "writer" else "writer"]
        if t.mode == "reason":
            return x["format"]
    if t.evidence == "index-mismatch":
        return x["reader"]
    if t.evidence == "check-client":
        return x["index"]
    return None


def example():
    return Swarm(
        {"format": "0", "writer": "1", "reader": "0", "index": "0", "client": "0"},
        budget=16,
    )


if __name__ == "__main__":
    swarm = example()
    print("verified", swarm.solve(verify, worker))
    for e in swarm.events:
        print(*e)
