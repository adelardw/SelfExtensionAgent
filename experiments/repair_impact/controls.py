"""Offline assay controls only. Never imported by the agent or the live benchmark."""

import asyncio
import json

from experiments.seven.projects import PROJECTS, grade, tree


def interventions(name):
    if name == "zipp":
        # The wildcard may match zero characters while the separator still consumes one.
        anchor = r""".replace('\\*\\*', r'.*')"""
        yield "wildcard_only", anchor, anchor.replace(".*", ".*?")
        yield (
            "optional_directory",
            anchor,
            (r""".replace('\\*\\*/', r'(?:.*/)?')""" + "\n            " + anchor),
        )
    else:
        anchor = '        default = match["default"]'
        # Change only the literal's interpretation after capture, before construction.
        common = (
            anchor
            + """
        if default is None and "-" in name:
            key, _, fallback = name.partition("-")
            if re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", key):
"""
        )
        yield (
            "split_all",
            anchor,
            common + '                name, default = key, fallback.split("-")[0]',
        )
        yield (
            "split_once",
            anchor,
            common + "                name, default = key, fallback",
        )

        # Include the capture boundary. A downstream split never sees a colon in the fallback.
        capture = r"""(?P<name>[^\}:]*)
        (?::-
            (?P<default>[^\}]*)
        )?"""
        yield (
            "capture_boundary",
            capture,
            r"""(?P<name>[a-zA-Z_][a-zA-Z_0-9]* (?=-) | [^\}:]*)
        (?:
            (?: :- | - )
            (?P<default>[^\}]*)
        )?""",
        )


async def run():
    report = {}
    for name, (_, entry, _, _, hidden) in PROJECTS.items():
        files = tree(name)
        original = files[entry].decode()
        report[name] = {"original": await grade(files, hidden)}
        for label, anchor, after in interventions(name):
            assert original.count(anchor) == 1
            candidate = {**files, entry: original.replace(anchor, after).encode()}
            report[name][label] = await grade(candidate, hidden)
    return report


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run()), indent=2))
