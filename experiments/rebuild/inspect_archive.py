"""Audit one replay with protocol rejection counts, never record provider text."""

import asyncio
from unittest.mock import patch

from . import archive

events = []
generate = archive.Resume.__call__
save = archive.run.save


async def trace(self, messages, schema, effort):
    try:
        answer = await generate(self, messages, schema, effort)
    except ValueError as exc:
        item = [schema.__name__, type(exc).__name__]
        if hasattr(exc, "errors"):
            item.append([e["type"] for e in exc.errors()])
        events.append(item)
        raise
    events.append([schema.__name__, "returned"])
    return answer


def logged(path, row):
    row["protocol"] = events
    print(events)
    save(path.with_name("archive-trace.json"), row)


if __name__ == "__main__":
    with (
        patch.object(archive.Resume, "__call__", trace),
        patch.object(archive.run, "save", logged),
    ):
        asyncio.run(archive.main())
