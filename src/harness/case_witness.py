"""Small public examples selected by separation of observed behaviour.

Only an operator-supplied catalogue is eligible. Never derive model input from
candidate output, pytest names, exception text or the independent evaluator.
"""

from itertools import combinations

from .peer_examples import public_line


def select(current, history, examples, *, fixed=False):
    """Cover the most distinct masks relative to current under a two-case cap.

    Require a failing witness when one is available. If no visible example
    discriminates, prefer a failing and a passing example over two failures.
    """
    if not current.failed or type(examples) is not dict:
        return ()
    pool = {}
    for key in sorted(current.cases or current.failed):
        if value := public_line(examples.get(key)):
            pool[key] = value
    if fixed:
        return tuple(
            {"example": pool[k], "passed": k not in current.failed}
            for k in list(pool)[:2]
        )
    failed = current.failed.intersection(pool)
    if not failed:
        return ()
    masks = {x.failed for x in history if current.compatible(x)}
    edges = {k: {mask for mask in masks if k in mask ^ current.failed} for k in pool}

    def merit(keys):
        return (
            len(set().union(*(edges[k] for k in keys))),
            any(k not in failed for k in keys),
            -sum(len(pool[k].encode()) for k in keys),
        )

    choices = (
        ks for n in (1, 2) for ks in combinations(pool, n) if failed.intersection(ks)
    )
    best = max(choices, key=merit)
    return tuple(
        {"example": pool[k], "passed": k not in failed}
        for k in sorted(best, key=lambda x: x not in failed)
    )


def examples_for(search, sample, check, prior, role):
    if not getattr(getattr(search, "joint", None), "witnesses", False):
        return ()
    catalog = getattr(search.o.ws, "public_case_examples", None)
    if catalog is None:
        catalog = search.o.harness.config.get("public_case_examples")
    if type(catalog) is not dict:
        return ()
    chosen = select(
        sample, prior, catalog.get(check), fixed=search.joint.witnesses == "fixed"
    )
    if chosen:
        search.record(
            "case-witness",
            role=role,
            count=len(chosen),
            contrast=any(x["passed"] for x in chosen),
        )
    return chosen


def observed(feedback, source, role):
    search = feedback.search
    if not getattr(getattr(search, "joint", None), "witnesses", False):
        return ()
    ledger = feedback.ledger
    if not ledger or len(search.checks) != 1 or source in feedback.incomplete:
        return ()
    check = search.checks[0]
    if check in ledger.unstable or check not in feedback.seeded:
        return ()
    sample = ledger.rows.get(source, {}).get(check)
    if not sample:
        return ()
    prior = [ledger.baseline[check]]
    for text, actor in feedback.archive.parents.items():
        if text in feedback.incomplete or not feedback.allowed(actor):
            continue
        row = ledger.rows.get(text, {}).get(check)
        if row:
            prior.append(row)
    return examples_for(search, sample, check, prior, role)
