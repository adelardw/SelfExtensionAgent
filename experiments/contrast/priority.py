"""Choose the earliest probe separating the earliest possible pair."""


def ordered(signatures):
    ids = [i for i, row in enumerate(signatures) if row is not None]
    if not ids:
        return None
    base = signatures[ids[0]]
    if not base:
        raise ValueError("empty probe set")
    for i in ids[1:]:
        for j, (x, y) in enumerate(zip(base, signatures[i], strict=True)):
            if x != y:
                return j
    return 0
