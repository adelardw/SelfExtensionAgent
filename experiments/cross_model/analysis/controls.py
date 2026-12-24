"""Offline verifier controls for both slices, isolated by the same executor."""

from concurrent.futures import ThreadPoolExecutor

from ..check import check
from ..data import load, tasks
from ..replication.run import tasks as more
from ..score import hidden


def control(item):
    key, task = item
    name, index = key.split("-")
    row = load(name)[int(index)]
    if name == "human":
        code = row["prompt"] + row["canonical_solution"]
    elif name == "mbpp":
        code = row["code"]
    else:
        code = "def solve(): return " + row["answer"].split("####")[-1].strip().replace(
            ",", ""
        )
    invalid = "def " + task["entry"] + "(*args): raise ValueError()"
    if not check(task, code, hidden(key)).ok or check(task, invalid, hidden(key)).ok:
        raise ValueError(key)
    return key


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=3) as pool:
        print(
            len(list(pool.map(control, (tasks() | more()).items()))),
            "paired controls passed",
        )
