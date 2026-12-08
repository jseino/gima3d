"""Offline descriptor example with archived, real QM9 molecules.

Run ``python examples/demo.py --output-dir outputs/demo`` after installation.
The default is the archived 72-column smoke schema.  To apply the paper's
2,756-column schema, add ``--schema artifacts/frozen/descriptor_schema.json``.
No model training or property accuracy is implied by this example.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from gima3d_fixed.descriptor import FrozenDescriptor, GROUPS
from gima3d_fixed.features import compare_raw, raw_features
from gima3d_fixed.molecule import Molecule


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/demo"))
    parser.add_argument("--schema", type=Path, default=None,
                        help="Saved descriptor schema; defaults to the archived smoke schema.")
    args = parser.parse_args(argv)
    fixtures = Path(__file__).resolve().parent / "fixtures"
    source = json.loads((fixtures / "qm9_small.json").read_text(encoding="utf-8"))
    schema_path = args.schema or fixtures / "smoke_descriptor_schema.json"
    descriptor = FrozenDescriptor.load(schema_path)
    ids, rows, scaled_rows, checks = [], [], [], []

    for item in source["molecules"]:
        molecule = Molecule.from_dict(item["molecule"])
        evaluated = descriptor.evaluate(molecule)
        ids.append(molecule.gdb_id)
        rows.append(descriptor.project(evaluated.values, standardize=False))
        scaled_rows.append(descriptor.project(evaluated.values, standardize=True))
        comparisons = {}
        for kind in ("translation", "rotation", "permutation", "mirror"):
            changed, audit = molecule.deform(kind, seed=73)
            if changed is None or not audit["valid"]:
                raise RuntimeError(f"Geometry operation failed: GDB{molecule.gdb_id} {kind}")
            comparison = compare_raw(evaluated.values, raw_features(changed, descriptor.basis),
                                     mirror=kind == "mirror")
            if not comparison["passed"]:
                raise RuntimeError(f"Descriptor check failed: GDB{molecule.gdb_id} {kind}: {comparison}")
            comparisons[kind] = {
                "passed": True,
                "max_abs_difference": comparison["max_abs_difference"],
                "n_raw_features": comparison["n_keys"],
            }
        if item["basis_hash"] == descriptor.basis_hash:
            comparison = compare_raw(item["expected_raw_features"], evaluated.values)
            if not comparison["passed"]:
                raise RuntimeError(f"Archived raw values differ: GDB{molecule.gdb_id}: {comparison}")
            comparisons["archived_raw_values"] = {"passed": True}
        checks.append({"gdb_id": molecule.gdb_id, "n_assignments": len(molecule.members),
                       "checks": comparisons,
                       "vocabulary_diagnostics": descriptor.vocabulary_diagnostics(evaluated.values)})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, matrix in (("descriptors_raw.csv", rows), ("descriptors_standardized.csv", scaled_rows)):
        with (args.output_dir / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["gdb_id", *descriptor.names])
            for gid, vector in zip(ids, matrix):
                writer.writerow([gid, *(format(float(value), ".17g") for value in vector)])
    with (args.output_dir / "feature_schema.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["column", "group", "feature_name", "training_mean", "training_std"])
        for index, name in enumerate(descriptor.names):
            writer.writerow([index, name.split("::", 1)[0], name,
                             format(float(descriptor.mean[index]), ".17g"),
                             format(float(descriptor.scale[index]), ".17g")])
    result = {
        "status": "passed",
        "purpose": "Offline descriptor and invariance example; no property model is trained.",
        "schema_mode": descriptor.mode,
        "schema_hash": descriptor.schema_hash,
        "n_molecules": len(ids),
        "n_features": len(descriptor.names),
        "group_counts": {group: len(descriptor.groups[group]) for group in GROUPS},
        "all_features_finite": bool(np.isfinite(rows).all() and np.isfinite(scaled_rows).all()),
        "dataset_source": source["source"],
        "molecules": checks,
    }
    (args.output_dir / "validation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Passed: {len(ids)} real QM9 molecules, {len(descriptor.names)} features, nine groups.")
    print(f"Schema mode: {descriptor.mode}; output: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
