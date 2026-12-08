"""Check the original full-width learners on 16 synthetic rows, on CPU or CUDA."""
import argparse
import json
from pathlib import Path

import numpy as np

from gima3d.resources import repository_root
from gima3d_fixed.descriptor import FrozenDescriptor
from gima3d_fixed.features import mirror_sign
from gima3d_next.runtime_check import check_runtime


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/runtime-smoke"))
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    parser.add_argument("--repository-root", type=Path)
    args = parser.parse_args(argv)
    root = repository_root(args.repository_root)
    descriptor = FrozenDescriptor.load(root / "artifacts/frozen/descriptor_schema.json")
    signs = np.array([mirror_sign(n) for n in descriptor.names])
    ctx = {"X": np.zeros((16, len(descriptor.names))), "groups": dict(descriptor.groups),
           "mirror_signs": signs, "mirror_offset": (signs - 1) * descriptor.mean / descriptor.scale}
    cfg = json.loads((root / "configs/paper.json").read_text())
    cfg["device"] = args.device
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = check_runtime(ctx, args.output_dir, cfg)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
