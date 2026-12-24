"""Precommit tasks, caps and paired order before any cloud requests."""

import asyncio
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from .tasks import CASES

HERE = Path(__file__).parent.resolve()
spec = spec_from_file_location(
    "experiments.voi.control_driver", HERE.parent / "voi/run.py"
)
driver = module_from_spec(spec)
spec.loader.exec_module(driver)
base = driver.base
base.ROOT = HERE / "trial"
base.CASES = CASES
base.ARMS = ("prior", "control")


def config(c, model, arm):
    return dict(driver.config(c, model, "addressed"), swarm_control=arm != "prior")


def manifest():
    m = driver.manifest()
    m["script_control"] = base.fingerprint(Path(__file__).read_text())
    m["protocol"] = (
        "Exploratory paired repair. Shared live verification fixes, toggle swarm_control only. "
        "Four seeded modules per task. Deterministic owner, model-generated worker repairs. "
        "Count all attempts. Success requires done, hidden pass, no error, within caps."
    )
    return m


base.config, base.manifest = config, manifest
if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    asyncio.run(base.main(sys.argv[1:]))
