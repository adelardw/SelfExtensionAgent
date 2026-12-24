"""Paired recovery ablation, reusing the frozen four-file driver privately."""

import asyncio
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from .tasks import CASES

HERE = Path(__file__).parent.resolve()
spec = spec_from_file_location(
    "experiments.hierarchical.voi_driver", HERE.parent / "hierarchical/run.py"
)
base = module_from_spec(spec)
spec.loader.exec_module(base)
base.CASES = CASES
base.ROOT = HERE / "trial"
base.ARMS = ("legacy", "silent", "broadcast", "addressed")
original_config, original_manifest = base.config, base.manifest


def config(c, model, arm):
    cfg = original_config(c, model, "shared")
    cfg.update(
        swarm_edge_mask=0 if arm == "silent" else 3,
        swarm_draft_channel=arm != "legacy",
        swarm_addressed=arm in ("addressed", "shared"),
        swarm_case_witness=True,
        public_case_examples={
            k: {str(i): row for i, row in enumerate(rows)}
            for k, rows in c["modules"].items()
        },
    )
    return cfg


def manifest():
    spec = original_manifest()
    spec["script_voi"] = base.fingerprint(Path(__file__).read_text())
    spec["protocol"] = (
        "Synthetic, paired four-file repair. Shared hierarchy throughout. Legacy vs broadcast "
        "isolates draft transport. Silent removes optional H/V. Broadcast vs addressed changes "
        "pair selection and delivery. Count all jobs. Success = done, hidden pass, no error, "
        "within caps. Owner replays seeds and checks. Only model workers supply repairs."
    )
    return spec


base.config, base.manifest = config, manifest
if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    asyncio.run(base.main(sys.argv[1:]))
