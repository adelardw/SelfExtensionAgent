"""Single allowed implementation file for both paired and unpaired trials."""

TOOLS = frozenset(
    [
        "tree",
        "read",
        "search",
        "grep",
        "diff",
        "context",
        "edit",
        "write",
        "check",
        "share",
        "evidence",
    ]
)


def changes_ok(tool, args, entry):
    if tool == "edit" and "changes" in args:
        items = args["changes"]
        return (
            isinstance(items, list)
            and 1 <= len(items) <= 8
            and all(
                isinstance(item, dict) and item.get("path") == entry for item in items
            )
        )
    return tool not in {"edit", "write"} or args.get("path") == entry


def allowed(name, args, entry):
    return (
        name in TOOLS
        and changes_ok(name, args, entry)
        and not (args.get("network") or args.get("project_write"))
    )
