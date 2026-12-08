#!/usr/bin/env python3
"""Read-only direct audit of the original and reproduced GIMA3D feature inputs.

Requires Python >=3.10 and NumPy. It does not import project/uploaded code,
refit descriptors, reconstruct geometry, train models, or edit its inputs.
All arithmetic matches the inspected trusted historical NN preprocessing.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import platform
import stat
import tempfile
from itertools import combinations
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np


EXPECTED_ORIGINAL = {
    "features_raw_float64.npy": "c5fb73c60c9cb08b3a07a42f0b764779110fb805c04bbe198bc673cf3a4ab63d",
    "descriptor_schema.json": "8f2ac80f4c4c7dd42a35965a95c46abd1693caf2221a3a2e7a183cf77e0d6b43",
    "dataset.json": "10329c2ad7bb18679cdb5af410b0b16088daf9c214536f7aed8bdbb56e7117b8",
    "basis.json": "c101c2a86cb88f488d2d88b8ca52a23dd93bca50610c536cf4636530171e47b9",
    "targets.json": "f439f6f9d2afdd6fa76100c942bddd5cbe4189eeebbcdfded010a8ad913eea92",
    "validation_summary.json": "cab19c8e79ad8bf98b33ea3c95cb896c66bcaf15b4013c8a3f4763577eb94335",
    "protocol.json": "cf5e008221d51e3a6472a4b29b591430ea13d53ed36d6fd185451ec4890975ce",
}
EXPECTED_WORKSTATION_MATRIX = "4c88e1c87c8479d7d20c367678ed4a080e9837ace64f05829c75db412b4b698c"
EXPECTED_RECONSTRUCTED_MATRIX = "88d443c47707f834cfe4df2f114190507b0b79c9fd04619aaf2f83da27654c71"
GROUPS = ("base_even", "global", "fixed_polarity", "bond_polarity", "graph3d", "angles", "polar_joint3", "torsion_even_odd", "gasteiger")
STAGES = ("raw64", "standardized64", "mirrored64", "standardized32", "mirrored32")


def require(value, message):
    if not value:
        raise ValueError(message)


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def json_write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def trusted_source_audit(repo):
    historical = repo / "provenance/historical/reference/results/paper5/source"
    current = repo / "src"
    source_files = {
        "historical_core": historical / "trace3d_next/core.py",
        "historical_train": historical / "trace3d_next/train.py",
        "historical_features": historical / "trace3d_fixed/features.py",
        "current_core": current / "gima3d_next/core.py",
        "current_train": current / "gima3d_next/train.py",
        "current_features": current / "gima3d_fixed/features.py",
    }
    trees = {key: ast.parse(path.read_text(encoding="utf-8")) for key, path in source_files.items()}
    checks = {}
    for name in ("_mirror", "_torch_prediction", "_fit_neural"):
        nodes = [next(n for n in trees[key].body if isinstance(n, ast.FunctionDef) and n.name == name)
                 for key in ("historical_train", "current_train")]
        checks[name] = ast.dump(nodes[0], include_attributes=False) == ast.dump(nodes[1], include_attributes=False)
    nodes = [next(n for n in trees[key].body if isinstance(n, ast.FunctionDef) and n.name == "mirror_sign")
             for key in ("historical_features", "current_features")]
    checks["mirror_sign"] = ast.dump(nodes[0], include_attributes=False) == ast.dump(nodes[1], include_attributes=False)
    # Check the three core expressions against the arithmetic used below.
    for variable, expression in (("z", "(block-mean)/scale"), ("offset", "(signs-1)*mean/scale")):
        expected = ast.dump(ast.parse(expression, mode="eval").body, include_attributes=False)
        for source in ("historical_core", "current_core"):
            matches = [n.value for n in ast.walk(trees[source]) if isinstance(n, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == variable for t in n.targets)]
            checks[source + "_" + variable] = any(ast.dump(n, include_attributes=False) == expected for n in matches)
    require(all(checks.values()), "Trusted historical/current preprocessing differs from the reviewed expressions")
    return {"source_files": {key: {"relative_path": str(path.relative_to(repo)), "sha256": sha_file(path)}
                             for key, path in source_files.items()}, "AST_checks": checks,
            "project_code_executed": False}


def verified_original(zip_path, temporary):
    metadata = {}
    with ZipFile(zip_path) as archive:
        members = archive.infolist()
        names = [entry.filename for entry in members]
        require(len(names) == len(set(names)) and len(names) <= 500, "Duplicate or excessive ZIP members")
        require(sum(entry.file_size for entry in members) <= 1024 ** 3, "Excessive ZIP size")
        for entry in members:
            parts = PurePosixPath(entry.filename)
            require(not parts.is_absolute() and ".." not in parts.parts and "\\" not in entry.filename,
                    "Unsafe archive member name")
            require(not stat.S_ISLNK(entry.external_attr >> 16), "Archive symlink rejected")
        for name, expected in EXPECTED_ORIGINAL.items():
            require(name in names, "Missing original input: " + name)
            digest = hashlib.sha256()
            if name.endswith(".npy"):
                destination = temporary / name
                with archive.open(name) as stream, destination.open("xb") as target:
                    for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                        digest.update(block)
                        target.write(block)
            else:
                raw = archive.read(name)
                digest.update(raw)
                metadata[name.removesuffix(".json")] = json.loads(raw)
            require(digest.hexdigest() == expected, "Original input SHA-256 mismatch: " + name)
    return metadata, temporary / "features_raw_float64.npy"


def load_matrix(path, expected):
    require(sha_file(path) == expected, "Matrix SHA-256 mismatch: " + str(path))
    matrix = np.load(path, mmap_mode="r", allow_pickle=False)
    require(matrix.shape == (10000, 2756) and matrix.dtype == np.dtype("<f8"), "Matrix shape/dtype mismatch")
    return matrix


def verified_original_directory(directory):
    metadata = {}
    for name, expected in EXPECTED_ORIGINAL.items():
        path = directory / name
        require(path.is_file() and not path.is_symlink(), "Missing or linked original input: " + name)
        require(sha_file(path) == expected, "Original input SHA-256 mismatch: " + name)
        if name.endswith(".json"):
            metadata[name.removesuffix(".json")] = json_read(path)
    return metadata, directory / "features_raw_float64.npy"


class Accumulator:
    def __init__(self, width):
        self.count = np.zeros(width, dtype=np.int64)
        self.bit_count = np.zeros(width, dtype=np.int64)
        self.max_abs = np.zeros(width, dtype=np.float64)
        self.sum_squared = np.zeros(width, dtype=np.float64)
        self.changed_rows = 0
        self.bit_changed_rows = 0

    def update(self, left, right):
        difference = np.abs(left.astype(np.float64) - right.astype(np.float64))
        unequal = left != right
        bit_type = np.uint32 if left.dtype.itemsize == 4 else np.uint64
        bit_unequal = left.view(bit_type) != right.view(bit_type)
        self.count += np.count_nonzero(unequal, axis=0)
        self.bit_count += np.count_nonzero(bit_unequal, axis=0)
        self.max_abs = np.maximum(self.max_abs, difference.max(axis=0))
        self.sum_squared += np.sum(difference * difference, axis=0)
        self.changed_rows += int(np.count_nonzero(np.any(unequal, axis=1)))
        self.bit_changed_rows += int(np.count_nonzero(np.any(bit_unequal, axis=1)))

    def summary(self, columns, n_rows, all_columns=False):
        count, bits = int(self.count[columns].sum()), int(self.bit_count[columns].sum())
        result = {
            "compared_elements": n_rows * len(columns),
            "different_values": count, "different_bits": bits,
            "value_equal": count == 0, "bitwise_equal": bits == 0,
            "signed_zero_only_differences": bits - count,
            "changed_columns": int(np.count_nonzero(self.count[columns])),
            "bit_changed_columns": int(np.count_nonzero(self.bit_count[columns])),
            "max_absolute_difference": float(self.max_abs[columns].max()),
            "rms_difference": float(np.sqrt(self.sum_squared[columns].sum() / (n_rows * len(columns)))),
        }
        if all_columns:
            result.update(changed_rows=self.changed_rows, bit_changed_rows=self.bit_changed_rows)
        return result


def transformed(raw, schema, signs):
    mean = np.asarray(schema["mean"], dtype=np.float64)
    scale = np.asarray(schema["scale"], dtype=np.float64)
    normal = (raw - mean) / scale
    offset = (signs - 1) * mean / scale
    mirror = normal * signs + offset
    return {"raw64": raw, "standardized64": normal, "mirrored64": mirror,
            "standardized32": normal.astype(np.float32), "mirrored32": mirror.astype(np.float32)}


def audit_scope(matrices, schemas, signs, rows, groups, block_size):
    pairs = list(combinations(matrices, 2))
    statistics = {a + "_vs_" + b: {stage: Accumulator(matrices[a].shape[1]) for stage in STAGES} for a, b in pairs}
    hashes = {label: {stage: hashlib.sha256() for stage in STAGES} for label in matrices}
    for start in range(0, len(rows), block_size):
        selected = rows[start:start + block_size]
        arrays = {label: transformed(np.asarray(matrix[selected], dtype=np.float64), schemas[label], signs)
                  for label, matrix in matrices.items()}
        for label, stages in arrays.items():
            for stage, array in stages.items():
                require(np.isfinite(array).all(), "Non-finite values: " + label + "/" + stage)
                canonical_dtype = "<f4" if array.dtype.itemsize == 4 else "<f8"
                hashes[label][stage].update(np.ascontiguousarray(array, dtype=canonical_dtype).tobytes())
        for a, b in pairs:
            for stage in STAGES:
                statistics[a + "_vs_" + b][stage].update(arrays[a][stage], arrays[b][stage])
    summary = {}
    all_columns = np.arange(matrices["A"].shape[1])
    for pair, stages in statistics.items():
        summary[pair] = {stage: accumulator.summary(all_columns, len(rows), True) for stage, accumulator in stages.items()}
        summary[pair]["groups"] = {group: {stage: accumulator.summary(columns, len(rows)) for stage, accumulator in stages.items()}
                                   for group, columns in groups.items()}
    return summary, {label: {stage: digest.hexdigest() for stage, digest in stages.items()} for label, stages in hashes.items()}, statistics


def execute(args):
    out = args.output_dir.resolve()
    original_source = args.original_zip if args.original_zip else args.original_dir
    inputs = [original_source.resolve(), args.workstation_dir.resolve(), args.trusted_repo.resolve()]
    if args.candidate_npy:
        inputs.append(args.candidate_npy.resolve())
    require(all(out != path and path not in out.parents for path in inputs), "Output must be outside input paths")
    out.mkdir(parents=True, exist_ok=False)
    source = trusted_source_audit(args.trusted_repo)
    with tempfile.TemporaryDirectory(prefix="gima3d_direct_audit_") as temp:
        original, original_path = (verified_original(args.original_zip, Path(temp)) if args.original_zip
                                   else verified_original_directory(args.original_dir))
        workstation = {name: json_read(args.workstation_dir / (name + ".json"))
                       for name in ("descriptor_schema", "dataset", "basis", "targets", "validation_summary", "protocol")}
        a_schema, b_schema = original["descriptor_schema"], workstation["descriptor_schema"]
        require(original["dataset"] == workstation["dataset"], "Dataset identities/order/splits differ")
        require(original["targets"] == workstation["targets"], "Targets differ")
        require(a_schema["names"] == b_schema["names"], "Feature names/order differ")
        require(a_schema["selected_support"] == b_schema["selected_support"], "Feature support differs")
        require(a_schema["basis"] == original["basis"]["basis"], "Original basis/schema inconsistency")
        names = a_schema["names"]
        signs = np.asarray([-1.0 if name.startswith("torsion_even_odd::") and "|weighted_sin" in name else 1.0 for name in names])
        require(int((signs < 0).sum()) == 100, "Expected 100 mirror-odd features")
        for schema in (a_schema, b_schema):
            mean, scale = np.asarray(schema["mean"]), np.asarray(schema["scale"])
            require(mean.shape == (2756,) and scale.shape == (2756,) and np.isfinite(mean).all()
                    and np.isfinite(scale).all() and np.all(scale > 0), "Invalid saved scaler")
        groups = {group: np.flatnonzero([name.split("::", 1)[0] == group for name in names]) for group in GROUPS}
        require(sum(len(v) for v in groups.values()) == len(names), "Missing feature groups")
        matrices = {"A": load_matrix(original_path, EXPECTED_ORIGINAL["features_raw_float64.npy"]),
                    "B": load_matrix(args.workstation_dir / "features_raw_float64.npy", EXPECTED_WORKSTATION_MATRIX)}
        schemas = {"A": a_schema, "B": b_schema}
        if args.candidate_npy:
            matrices["C"] = load_matrix(args.candidate_npy, EXPECTED_RECONSTRUCTED_MATRIX)
            schemas["C"] = a_schema
        ids = original["dataset"]["execution_gdb_ids"]
        positions = {gid: i for i, gid in enumerate(ids)}
        scopes = {"all": np.arange(len(ids), dtype=np.int64)}
        scopes.update({key: np.asarray([positions[gid] for gid in split], dtype=np.int64)
                       for key, split in original["dataset"]["splits_by_gdb_id"].items()})
        require(sorted(np.concatenate([scopes[key] for key in ("train", "valid", "test")]).tolist()) == list(range(10000)), "Invalid splits")
        comparisons, hashes = {}, {}
        per_feature = out / "per_feature_comparison.csv"
        with per_feature.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["pair", "feature_index", "group", "feature_name", "stage", "different_values", "different_bits", "max_absolute_difference", "rms_difference"])
            for scope, rows in scopes.items():
                print(f"Comparing {scope}: {len(rows)} molecules x {len(names)} features", flush=True)
                summary, scope_hashes, stats = audit_scope(matrices, schemas, signs, rows, groups, args.block_size)
                comparisons[scope], hashes[scope] = summary, scope_hashes
                if scope == "all":
                    for pair, stages in stats.items():
                        for stage, acc in stages.items():
                            for column, name in enumerate(names):
                                writer.writerow([pair, column, name.split("::", 1)[0], name, stage, int(acc.count[column]),
                                                 int(acc.bit_count[column]), float(acc.max_abs[column]), float(np.sqrt(acc.sum_squared[column] / len(rows)))])
        with (out / "split_group_comparison.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            fields = ["compared_elements", "different_values", "different_bits", "value_equal", "bitwise_equal", "signed_zero_only_differences", "changed_columns", "max_absolute_difference", "rms_difference"]
            writer.writerow(["scope", "pair", "group", "stage"] + fields)
            for scope, pairs in comparisons.items():
                for pair, stages in pairs.items():
                    for group in ("all", *GROUPS):
                        data = stages if group == "all" else stages["groups"][group]
                        for stage in STAGES:
                            writer.writerow([scope, pair, group, stage] + [data[stage][key] for key in fields])
        normal_equal = comparisons["all"]["A_vs_B"]["standardized32"]["bitwise_equal"]
        mirror_equal = comparisons["all"]["A_vs_B"]["mirrored32"]["bitwise_equal"]
        report = {
            "status": "completed_direct_elementwise_comparison_to_verified_original",
            "original_saved_matrix_recovered": True,
            "original_zip_sha256": sha_file(args.original_zip) if args.original_zip else None,
            "original_input_source_kind": "zip" if args.original_zip else "directory",
            "verified_original_file_sha256": EXPECTED_ORIGINAL,
            "matrix_file_sha256": {"A": EXPECTED_ORIGINAL["features_raw_float64.npy"], "B": EXPECTED_WORKSTATION_MATRIX,
                                   **({"C": EXPECTED_RECONSTRUCTED_MATRIX} if args.candidate_npy else {})},
            "labels": {"A": "Actual historical saved raw matrix with historical saved schema",
                       "B": "Workstation refitted raw matrix with its own saved schema",
                       **({"C": "Current-runtime recomputation using historical frozen basis and historical saved schema"} if args.candidate_npy else {})},
            "n_molecules": 10000, "n_features": 2756, "n_mirror_odd_columns": 100,
            "split_sizes": {key: len(value) for key, value in scopes.items()},
            "dataset_json_exactly_equal": True, "targets_json_exactly_equal": True,
            "feature_names_order_exactly_equal": True, "selected_support_exactly_equal": True,
            "standardization": "z=(raw-mean)/scale; all operands float64; each matrix uses its own saved scaler (C uses original A scaler)",
            "mirror": "z_mirror=z*sign+(sign-1)*mean/scale, all float64; then cast to float32 immediately before the neural network",
            "bit_comparison": "Unsigned integer views of finite float32/float64; +0 and -0 are distinguished",
            "tensor_hash_definition": "SHA-256 of C-order little-endian numeric payload bytes; no .npy header; each split follows its saved gdb_id order",
            "runtime": {"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()},
            "original_descriptor_runtime": original["protocol"].get("environment"),
            "workstation_descriptor_runtime": workstation["protocol"].get("environment"),
            "trusted_preprocessing_source_audit": source,
            "comparisons": comparisons, "tensor_payload_sha256": hashes,
            "normal_float32_feature_inputs_bitwise_equal_A_B": normal_equal,
            "mirror_float32_feature_inputs_bitwise_equal_A_B": mirror_equal,
            "historical_in_memory_neural_tensor_archive_compared": False,
            "neural_tensor_comparison_method": "Reconstruct the neural feature tensors here from each verified saved raw matrix/schema, using the inspected historical/current preprocessing; compare their numeric values and bits directly.",
            "neural_feature_input_claim_scope": (
                "The ordinary and mirrored float32 feature inputs to the inspected neural pipeline are bitwise equal across the actual historical and workstation inputs, for all 10000 rows and all feature columns; this also covers any unchanged column subset."
                if normal_equal and mirror_equal else
                "Use the direct stage/split comparison results; full neural feature-input bitwise equality is not established."),
            "limits": [
                "No model training, saved-weight inference, or prediction-result equivalence test was performed.",
                "Historical in-memory neural tensors were not archived in the supplied input ZIP; the comparison reconstructs them from the verified saved inputs and inspected preprocessing.",
                "Feature-input identity alone does not prove identical retraining trajectories across devices, library versions, or nondeterministic kernels.",
                "The numerical cause is not uniquely assigned to Python, BLAS, CPU, or a specific library by matrix comparison alone.",
                "The direct feature-input audit does not rerun geometric perturbation/stress evaluations or baseline descriptor calculations.",
                "Target JSON equality is verified; normalized target tensors and target-unit conversions are outside this feature-input audit.",
            ],
            "input_files_modified": False, "uploaded_code_executed": False,
            "descriptor_calculation_performed": False, "model_training_performed": False,
            "audit_script_sha256": sha_file(Path(__file__)),
        }
        json_write(out / "direct_input_comparison.json", report)
        for matrix in matrices.values():
            matrix._mmap.close()
        print(json.dumps({"status": report["status"], "normal_float32_bitwise_equal": normal_equal,
                          "mirror_float32_bitwise_equal": mirror_equal,
                          "A_B_raw_max_abs": comparisons["all"]["A_vs_B"]["raw64"]["max_absolute_difference"]}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    original = parser.add_mutually_exclusive_group(required=True)
    original.add_argument("--original-zip", type=Path)
    original.add_argument("--original-dir", type=Path)
    parser.add_argument("--workstation-dir", type=Path, required=True)
    parser.add_argument("--candidate-npy", type=Path)
    parser.add_argument("--trusted-repo", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory; existing output is never overwritten")
    parser.add_argument("--block-size", type=int, default=256)
    args = parser.parse_args()
    require(args.block_size > 0, "Block size must be positive")
    execute(args)


if __name__ == "__main__":
    main()
