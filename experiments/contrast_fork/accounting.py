"""Conservative accounting for closed receipts, independent of repair outcomes."""

RESERVE = 5_000_000


def local_refusal(row):
    """The owner attempted an action, but the final request never reached transport."""
    u = row["usage"]
    sent = [p["actor"] for p in row["packets"]]
    return (
        not u["failed_requests"]
        and not u["cost_estimated"]
        and row["actors"] == sent + ["main"]
        and u["calls"] == len(sent)
        and row["problems"][-1:] == [["main", "BudgetExceeded", None]]
        and row["status"] == "paused"
        and row["stop"] == "budget_or_provider"
    )


def closed_debit(path, row):
    u = row["usage"]
    if u["cost"] is None or not 0 <= u["cost"] <= 0.005:
        raise ValueError(f"unaccounted {path.name}")
    match = u["calls"] == len(row["actors"]) == len(row["packets"])
    if u["failed_requests"] or u["cost_estimated"] or not (match or local_refusal(row)):
        return RESERVE
    return round(u["cost"] * 1e9)
