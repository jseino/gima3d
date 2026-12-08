"""Reproduce the prediction tables from the records distributed with this package.

No model is trained and no descriptor is generated. TRACE-3D metrics are computed
from the saved, original-unit predictions of each seed. External fixed-length
comparators supply recorded per-seed metrics, which are reaggregated. ViSNet
supplies single-seed metric CSVs whose file hashes are checked against its seal.
The distinction is retained in the provenance columns and verification report.

API
---
seed_df, summary_df, audit = reproduce_metrics()
write_outputs(seed_df, summary_df, audit)

Running this file directly writes the same four outputs next to this script.
Only the Python standard library, NumPy, and pandas are required.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


OUTPUT_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = OUTPUT_DIR.parent
RESULTS_DIR = PACKAGE_DIR / "results"
CODE_DIR = PACKAGE_DIR / "code"

SEED_COLUMNS = [
    "method", "family", "target", "unit", "seed", "n", "n_features",
    "n_parameters", "mae", "rmse", "r2", "provenance",
]
SUMMARY_COLUMNS = [
    "method", "family", "target", "unit", "n_seeds", "n_features",
    "n_parameters", "mae_mean", "mae_sd", "rmse_mean", "rmse_sd",
    "r2_mean", "r2_sd", "provenance",
]
METRICS = ("mae", "rmse", "r2")
COMPARATORS = {"SOAP", "MBTR", "HDAD", "MBDF", "RDKit-All", "RDKit-FP+2D"}
METHOD_ORDER = [
    "TRACE-3D", "SOAP", "MBTR", "HDAD-adapted", "MBDF", "RDKit-All",
    "RDKit-FP+2D", "ViSNet",
]
FAMILY_ORDER = ["xgboost", "residual_flat", "residual_block", "ViSNet"]
TRACE_PROVENANCE = "recomputed_from_saved_seed_test_predictions"
EXTERNAL_PROVENANCE = "reaggregated_from_recorded_seed_metrics"
VISNET_PROVENANCE = "recorded_test_metrics_csv_sha256_verified"


def _require(condition, message):
    if not condition:
        raise ValueError("Prediction-record verification failed: " + message)


def _read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _sha_file(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _digest(value):
    return _sha_bytes(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                ensure_ascii=False, allow_nan=False).encode("utf-8"))


def _json_bytes(value, *, sort_keys=False):
    # Match the original writers: no trailing newline.
    return json.dumps(value, sort_keys=sort_keys, indent=2, ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _under(root, relative):
    relative = Path(relative)
    _require(not relative.is_absolute() and ".." not in relative.parts,
             "invalid record path: " + str(relative))
    path = (root / relative).resolve()
    _require(path.is_relative_to(root.resolve()), "path escapes record directory")
    return path


def _relative(path):
    return str(Path(path).resolve().relative_to(PACKAGE_DIR.resolve()))


def _inventory(rows, label):
    indexed = {row["path"]: row for row in rows}
    _require(len(indexed) == len(rows), label + " contains duplicate paths")
    return indexed


def _verify_file(path, entry):
    _require(path.is_file(), "missing file: " + str(path))
    _require(path.stat().st_size == entry["size"], "file size: " + str(path))
    actual = _sha_file(path)
    _require(actual == entry["sha256"], "file SHA-256: " + str(path))
    return actual


def _near(actual, recorded, label):
    if actual is None or recorded is None:
        _require(actual is None and recorded is None, label + " missing-value mismatch")
        return 0.0
    _require(np.isfinite(actual) and np.isfinite(recorded), label + " is not finite")
    _require(np.isclose(actual, recorded, rtol=1e-12, atol=1e-12),
             f"{label}: calculated {actual!r}, recorded {recorded!r}")
    return abs(float(actual) - float(recorded))


def _summarize(rows):
    first = rows[0]
    for field in ("method", "family", "target", "unit", "n_features", "n_parameters", "provenance", "n"):
        _require(all(row[field] == first[field] for row in rows),
                 f"inconsistent {field} within {first['method']}/{first['target']}/{first['family']}")
    _require(len({row["seed"] for row in rows}) == len(rows), "duplicate evaluation seed")
    result = {key: first[key] for key in
              ("method", "family", "target", "unit", "n_features", "n_parameters", "provenance")}
    result["n_seeds"] = len(rows)
    for metric in METRICS:
        values = np.asarray([row[metric] for row in rows], dtype=np.float64)
        _require(np.isfinite(values).all(), "nonfinite metric: " + metric)
        result[metric + "_mean"] = float(values.mean())
        result[metric + "_sd"] = float(values.std(ddof=1)) if len(values) > 1 else None
    return result


def _verify_summary(calculated, recorded, label):
    for key in ("target", "unit", "n_seeds"):
        _require(calculated[key] == recorded[key], label + ": " + key)
    if "n_features" in recorded:
        _require(calculated["n_features"] == recorded["n_features"], label + ": n_features")
    return max(_near(calculated[metric + suffix], recorded[metric + suffix],
                     label + ": " + metric + suffix)
               for metric in METRICS for suffix in ("_mean", "_sd"))


def _prediction_metrics(target, prediction):
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    _require(target.shape == prediction.shape and len(target) > 1,
             "prediction/target shapes do not match")
    _require(np.isfinite(target).all() and np.isfinite(prediction).all(),
             "nonfinite saved predictions or targets")
    difference = prediction - target
    denominator = float(np.square(target - target.mean()).sum())
    _require(denominator > 0, "constant test target cannot yield the reported R2")
    return {"n": len(target), "mae": float(np.abs(difference).mean()),
            "rmse": float(np.sqrt(np.square(difference).mean())),
            "r2": float(1.0 - np.square(difference).sum() / denominator)}


def _trace_metrics(config, receipt):
    base = RESULTS_DIR / "paper5"
    inventory = _inventory(_read_json(base / "return_inventory.json")["files"], "TRACE return inventory")
    checks = []
    for relative in ("paper_config.json", "input_receipt.json"):
        _verify_file(base / relative, inventory[relative])
    seed_rows, summaries, reference_ids = [], [], None
    target_references = {}
    max_seed_difference = max_summary_difference = 0.0
    target_units = dict(zip(receipt["target_names"], receipt["target_units"], strict=True))
    for target in config["targets"]:
        relative = f"targets/{target}/training/summary.json"
        summary_path = base / relative
        summary_hash = _verify_file(summary_path, inventory[relative])
        saved = _read_json(summary_path)
        _require(saved["status"] == "passed", target + " TRACE training incomplete")
        _require(saved["n_features"] == receipt["n_features"], target + " TRACE feature count")
        _require(saved["input_manifest"]["source"] == receipt["source"] and
                 saved["input_manifest"]["targets_sha256"] == receipt["targets_sha256"],
                 target + " TRACE input identity")
        _require(saved["configuration"]["seeds"] == config["seeds"], target + " TRACE configured seeds")
        _require({m["family"] for m in saved["models"]} == set(config["models"]) and
                 len(saved["models"]) == len(config["models"]), target + " TRACE model families")
        for model in saved["models"]:
            family, seeds = model["family"], model["seeds"]
            _require(seeds == config["seeds"] and model["n_seeds"] == len(seeds),
                     target + "/" + family + " TRACE seed order")
            _require(len(model["parameter_counts"]) == len(seeds) and
                     len(model["seed_test_metrics"]) == len(seeds), "TRACE seed-record lengths")
            pred_relative = f"targets/{target}/training/{family}/predictions.npz"
            _require(model["predictions_file"] == f"{family}/predictions.npz", "TRACE prediction-file reference")
            pred_path = base / pred_relative
            pred_hash = _verify_file(pred_path, inventory[pred_relative])
            with np.load(pred_path, allow_pickle=False) as arrays:
                ids = {split: np.array(arrays[split + "_gdb_ids"], copy=True)
                       for split in ("valid", "test")}
                for split, values in ids.items():
                    _require(values.ndim == 1 and len(set(values.tolist())) == len(values),
                             "TRACE duplicate/invalid " + split + " IDs")
                _require(not set(ids["valid"]) & set(ids["test"]), "TRACE validation/test ID overlap")
                if reference_ids is None:
                    reference_ids = ids
                else:
                    _require(all(np.array_equal(ids[k], reference_ids[k]) for k in ids),
                             target + "/" + family + " TRACE split IDs")
                _require(arrays["target_names"].tolist() == [target] and
                         arrays["target_units"].tolist() == [target_units[target]],
                         "TRACE prediction target/unit labels")
                observed = np.asarray(arrays["test_target"], dtype=np.float64)
                predictions = np.asarray(arrays["seed_test_predictions"], dtype=np.float64)
                _require(observed.shape == (len(ids["test"]), 1) and
                         predictions.shape == (len(seeds), len(ids["test"]), 1),
                         "TRACE per-seed prediction dimensions")
                if target in target_references:
                    _require(np.array_equal(observed, target_references[target]), "TRACE test target mismatch")
                else:
                    target_references[target] = observed.copy()
                rows = []
                for index, seed in enumerate(seeds):
                    calculated = _prediction_metrics(observed, predictions[index])
                    stored_metrics = model["seed_test_metrics"][index]
                    _require(len(stored_metrics) == 1, "TRACE must have one target per model")
                    recorded = stored_metrics[0]
                    _require(recorded["target"] == target and recorded["unit"] == target_units[target]
                             and recorded["n"] == calculated["n"], "TRACE per-seed metric labels/count")
                    for metric in METRICS:
                        max_seed_difference = max(max_seed_difference,
                            _near(calculated[metric], recorded[metric], f"TRACE/{target}/{family}/{seed}/{metric}"))
                    n_parameters = model["parameter_counts"][index]
                    _require(model["model_metadata"][index]["n_parameters"] == n_parameters,
                             "TRACE parameter-count metadata mismatch")
                    rows.append({"method": "TRACE-3D", "family": family, "target": target,
                        "unit": target_units[target], "seed": int(seed),
                        "n_features": int(saved["n_features"]), "n_parameters": n_parameters,
                        **calculated, "provenance": TRACE_PROVENANCE})
            aggregate = _summarize(rows)
            recorded_summary = model["seed_metric_summary"]["test"]
            _require(len(recorded_summary) == 1, "TRACE summary target count")
            max_summary_difference = max(max_summary_difference,
                _verify_summary(aggregate, recorded_summary[0], f"TRACE/{target}/{family}"))
            seed_rows.extend(rows)
            summaries.append(aggregate)
            checks.append({"target": target, "family": family, "seeds": seeds,
                "summary_file": _relative(summary_path), "summary_sha256": summary_hash,
                "predictions_file": _relative(pred_path), "predictions_sha256": pred_hash})
    expected = len(config["targets"]) * len(config["models"]) * len(config["seeds"])
    _require(len(seed_rows) == expected, "TRACE evaluation count")
    return seed_rows, summaries, reference_ids, {
        "evaluation_count": len(seed_rows), "summary_count": len(summaries),
        "calculated_from_original_unit_seed_predictions": True,
        "ensemble_prediction_is_not_the_reported_primary_metric": True,
        "max_absolute_seed_metric_difference": max_seed_difference,
        "max_absolute_summary_difference": max_summary_difference,
        "files_verified_against_return_inventory": checks,
    }


def _verify_visnet_metadata(marker, config, receipt, reference_ids):
    body = dict(marker)
    seal = body.pop("seal_sha256")
    _require(_digest(body) == seal, "ViSNet completion seal")
    _require(marker["status"] == "passed" and marker["role"] == "visnet" and
             marker["synthetic"] is False, "ViSNet completion status")
    identity = marker["run_identity"]
    contract = identity["trace_contract"]
    vconfig = identity["visnet_config"]
    _require(contract["config"] == config and _digest(config) == marker["paper_config_sha256"],
             "ViSNet common paper configuration")
    _require(marker["targets"] == config["targets"] == identity["target_names"] == vconfig["targets"],
             "ViSNet target list")
    _require(marker["seeds"] == [identity["reference_seed"]] == [vconfig["seed"]],
             "ViSNet actual seed (not the TRACE contract seed list)")
    _require(_digest(identity)[:20] == Path(marker["run_dir"]).name, "ViSNet run-identity directory")
    geometry = marker["geometry_manifest"]
    geometry_body = dict(geometry)
    inner_hash = geometry_body.pop("sha256")
    _require(_digest(geometry_body) == inner_hash and
             _digest(geometry) == marker["geometry_manifest_sha256"], "ViSNet geometry-manifest digests")
    _require(marker["input_receipt"]["source"] == contract["source_results"] and
             marker["input_receipt"]["targets_sha256"] == contract["targets_sha256"],
             "ViSNet receipt/TRACE contract")
    restored_receipt = dict(receipt)
    restored_receipt["input_dir"] = marker["input_receipt"]["input_dir"]
    _require(restored_receipt == marker["input_receipt"], "TRACE/ViSNet receipt differs beyond input_dir")
    receipt_hash = _sha_bytes(_json_bytes(restored_receipt, sort_keys=False))
    inventory = _inventory(marker["inventory"], "ViSNet inventory")
    reconstructed = {
        "run_identity.json": identity, "input_receipt.json": marker["input_receipt"],
        "geometry_manifest.json": geometry, "paper_config.json": config,
        "visnet_config.json": vconfig,
    }
    reconstructed_checks = []
    for relative, value in reconstructed.items():
        serialized = _json_bytes(value, sort_keys=True)
        entry = inventory[relative]
        _require(len(serialized) == entry["size"] and _sha_bytes(serialized) == entry["sha256"],
                 "ViSNet reconstructed JSON bytes: " + relative)
        reconstructed_checks.append(relative)
    source_checks = []
    for source in (identity["source_hashes"], contract["source_hashes"]):
        for relative, expected in source.items():
            path = _under(CODE_DIR, relative)
            actual = _sha_file(path)
            _require(actual == expected, "distributed source SHA-256: " + relative)
            source_checks.append({"path": _relative(path), "sha256": actual})
    geometry_ids = set(geometry["gdb_ids"])
    _require(len(geometry_ids) == len(geometry["gdb_ids"]) == receipt["n_molecules"],
             "ViSNet geometry ID count")
    for split in ("valid", "test"):
        _require(marker["split_ids"][split] == reference_ids[split].tolist(),
                 "ViSNet/TRACE ordered " + split + " IDs")
        _require(set(marker["split_ids"][split]) <= geometry_ids, "ViSNet split outside geometry manifest")
    return inventory, receipt_hash, {
        "completion_seal_verified": True,
        "run_identity_digest_prefix_verified": True,
        "geometry_manifest_inner_and_outer_digests_verified": True,
        "common_config_digest_verified": True,
        "embedded_json_inventory_matches": reconstructed_checks,
        "source_files_verified": source_checks,
        "ordered_valid_and_test_ids_equal_TRACE_prediction_ids": True,
        "actual_seeds": marker["seeds"], "trace_contract_seeds": config["seeds"],
        "split_sizes": {split: len(reference_ids[split]) for split in reference_ids},
        "recorded_identity_environment": identity["software"],
        "environment_scope": "Environment recorded when the run identity was created; per-fit/resume hardware is not independently checked.",
        "geometry_coordinates_in_this_record": False,
        "reconstructed_external_trace_input_receipt_sha256": receipt_hash,
    }


def _external_metrics(config, receipt, reference_ids, receipt_hash):
    seed_rows, summaries, checks, found = [], [], [], set()
    config_hash = _sha_file(RESULTS_DIR / "paper5/paper_config.json")
    _require(_sha_file(CODE_DIR / "paper_config.json") == config_hash, "distributed paper_config file bytes")
    target_units = dict(zip(receipt["target_names"], receipt["target_units"], strict=True))
    for path in sorted((RESULTS_DIR / "comparison").glob("*/external_completed.json")):
        marker = _read_json(path)
        method = marker["method"]
        _require(method in COMPARATORS and method not in found and path.parent.name == method,
                 "unexpected/duplicate comparator: " + method)
        found.add(method)
        _require(marker["status"] == "passed" and marker["synthetic"] is False and
                 marker["frozen_targets_rechecked"] is True, method + " completion flags")
        artifacts = marker["artifacts"]
        _require(artifacts["paper_config.json"] == config_hash, method + " paper_config bytes")
        _require(artifacts["trace_input_receipt.json"] == receipt_hash, method + " common-input receipt bytes")
        stress_path = RESULTS_DIR / "stress" / method / "identity.json"
        stress = _read_json(stress_path)
        feature_hash = artifacts["features/completed.json"]
        _require(feature_hash == stress["feature_identity"]["completed_sha256"],
                 method + " prediction/stress feature-completion reference")
        expected = {(target, family, int(seed))
            for target in config["targets"]
            for family in (config["models"] if target == "mu" else [config["ablation_family"]])
            for seed in config["seeds"]}
        recorded_keys = [(row["target"], row["family"], int(row["seed"])) for row in marker["metrics"]]
        _require(len(recorded_keys) == len(set(recorded_keys)) == marker["fit_count"] == len(expected)
                 and set(recorded_keys) == expected, method + " executed target/family/seed combinations")
        saved_summaries = {(row["target"], row["family"]): row for row in marker["summaries"]}
        _require(len(saved_summaries) == len(marker["summaries"]) == len({key[:2] for key in expected}),
                 method + " summary coverage/duplicates")
        grouped = {}
        for recorded in marker["metrics"]:
            _require(recorded["descriptor"] == method and recorded["unit"] == target_units[recorded["target"]],
                     method + " metric method/units")
            _require(recorded["n"] == len(reference_ids["test"]), method + " test sample count")
            _require(recorded["n_features"] > 0, method + " feature count")
            row = {"method": "HDAD-adapted" if method == "HDAD" else method,
                   "family": recorded["family"], "target": recorded["target"], "unit": recorded["unit"],
                   "seed": int(recorded["seed"]), "n": int(recorded["n"]),
                   "n_features": int(recorded["n_features"]), "n_parameters": recorded["n_parameters"],
                   **{metric: float(recorded[metric]) for metric in METRICS},
                   "provenance": EXTERNAL_PROVENANCE}
            grouped.setdefault((row["target"], row["family"]), []).append(row)
            seed_rows.append(row)
        max_difference = 0.0
        for key, rows in grouped.items():
            calculated = _summarize(rows)
            max_difference = max(max_difference, _verify_summary(calculated, saved_summaries[key],
                                     method + "/" + "/".join(key)))
            summaries.append(calculated)
        checks.append({"method": method, "completion_file": _relative(path),
            "completion_file_sha256": _sha_file(path), "version": marker["version"],
            "recorded_identity_hash": marker["identity_hash"],
            "identity_hash_recomputed": False,
            "identity_verification_scope": "Full external run_identity is not supplied; its recorded hash is retained, not independently reconstructed.",
            "evaluation_count": len(recorded_keys), "summary_count": len(grouped),
            "executed_seeds": sorted({key[2] for key in recorded_keys}),
            "max_absolute_summary_difference": max_difference,
            "paper_config_file_sha256_verified": config_hash,
            "reconstructed_trace_input_receipt_sha256_verified": receipt_hash,
            "prediction_and_stress_feature_completion_hash_matches": feature_hash,
            "stress_identity_file": _relative(stress_path),
            "feature_verification_scope": "Matching references to features/completed.json; the external feature matrix/completion body is not supplied.",
            "raw_prediction_arrays_supplied": False})
    _require(found == COMPARATORS, "missing comparator completion records: " + str(COMPARATORS - found))
    return seed_rows, summaries, checks


def _visnet_metrics(marker, inventory, reference_ids):
    base = RESULTS_DIR / "visnet"
    rows, summaries, checks = [], [], []
    units = dict(zip(marker["input_receipt"]["target_names"], marker["input_receipt"]["target_units"], strict=True))
    for target in marker["targets"]:
        relative = f"targets/{target}/training/metrics.csv"
        path = base / relative
        actual_hash = _verify_file(path, inventory[relative])
        # round_trip retains the precision of the original saved scalar values.
        frame = pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip")
        _require(len(frame) == 2 and set(frame["split"]) == {"valid", "test"}, "ViSNet metric CSV splits")
        _require((frame["family"] == "ViSNet").all() and (frame["target"] == target).all()
                 and (frame["unit"] == units[target]).all() and (frame["n_seeds"] == 1).all(),
                 target + " ViSNet metric CSV labels/seed count")
        _require(frame[[metric + "_sd" for metric in METRICS]].isna().all().all(),
                 "ViSNet single-seed SD must be missing, not zero")
        recorded = frame.loc[frame["split"] == "test"].iloc[0]
        row = {"method": "ViSNet", "family": "ViSNet", "target": target, "unit": units[target],
               "seed": int(marker["seeds"][0]), "n": len(reference_ids["test"]),
               "n_features": None, "n_parameters": None,
               **{metric: float(recorded[metric + "_mean"]) for metric in METRICS},
               "provenance": VISNET_PROVENANCE}
        rows.append(row)
        summaries.append(_summarize([row]))
        checks.append({"target": target, "file": _relative(path), "sha256": actual_hash,
                       "size": path.stat().st_size, "single_seed": int(row["seed"])})
    return rows, summaries, checks


def _ordered_frame(rows, columns, targets):
    method_order = {name: index for index, name in enumerate(METHOD_ORDER)}
    family_order = {name: index for index, name in enumerate(FAMILY_ORDER)}
    target_order = {name: index for index, name in enumerate(targets)}
    ordered = sorted(rows, key=lambda row: (method_order[row["method"]],
        target_order[row["target"]], family_order[row["family"]], row.get("seed", 0)))
    frame = pd.DataFrame(ordered, columns=columns)
    for column in ("seed", "n", "n_seeds", "n_features", "n_parameters"):
        if column in frame:
            frame[column] = frame[column].astype("Int64")
    return frame


def reproduce_metrics():
    """Return (seed_df, summary_df, audit_dict), raising on record inconsistency.

    The returned data contain 75 TRACE-3D, 210 external-comparator and five
    single-seed ViSNet evaluations in this release. The 62 summary rows are
    unique on (method, family, target). Missing ViSNet SDs/model sizes remain
    missing. No input file or output table is modified by this function.
    """
    config = _read_json(RESULTS_DIR / "paper5/paper_config.json")
    receipt = _read_json(RESULTS_DIR / "paper5/input_receipt.json")
    _require(config["targets"] == receipt["target_names"], "TRACE targets/common configuration")
    _require(len(set(config["seeds"])) == len(config["seeds"]), "duplicate configured TRACE seeds")
    trace_rows, trace_summaries, ids, trace_audit = _trace_metrics(config, receipt)
    visnet_path = RESULTS_DIR / "visnet/visnet_completed.json"
    marker = _read_json(visnet_path)
    inventory, receipt_hash, visnet_audit = _verify_visnet_metadata(marker, config, receipt, ids)
    external_rows, external_summaries, external_audit = _external_metrics(config, receipt, ids, receipt_hash)
    visnet_rows, visnet_summaries, csv_checks = _visnet_metrics(marker, inventory, ids)
    all_rows = trace_rows + external_rows + visnet_rows
    all_summaries = trace_summaries + external_summaries + visnet_summaries
    seed_df = _ordered_frame(all_rows, SEED_COLUMNS, config["targets"])
    summary_df = _ordered_frame(all_summaries, SUMMARY_COLUMNS, config["targets"])
    _require(not seed_df.duplicated(["method", "family", "target", "seed"]).any(), "duplicate output evaluation")
    _require(not summary_df.duplicated(["method", "family", "target"]).any(), "duplicate output summary")
    _require(int(summary_df["n_seeds"].sum()) == len(seed_df), "output evaluation/summary counts")
    visnet_audit.update({"completion_file": _relative(visnet_path),
        "completion_file_sha256": _sha_file(visnet_path), "metric_csvs_verified": csv_checks,
        "raw_prediction_arrays_supplied": False,
        "test_metrics_recomputed_from_prediction_arrays": False,
        "single_seed_standard_deviations": "missing, not zero",
        "model_sizes": "not supplied in the recovered metrics/completion records"})
    audit = {
        "status": "passed",
        "procedure": "No training or descriptor generation; saved TRACE predictions are scored, external seed metrics are reaggregated, and sealed ViSNet metric CSVs are read.",
        "metric_definitions": {"mae": "mean(abs(prediction - target))",
            "rmse": "sqrt(mean((prediction - target)**2))",
            "r2": "1 - sum((prediction-target)**2)/sum((target-test_target_mean)**2)",
            "aggregation": "arithmetic mean and sample standard deviation of per-seed scores (ddof=1); SD is missing for one seed"},
        "numeric_comparison_tolerance": {"relative": 1e-12, "absolute": 1e-12},
        "evaluation_counts": {"TRACE-3D": len(trace_rows), "external_fixed_length": len(external_rows),
            "ViSNet": len(visnet_rows), "total": len(seed_df)},
        "summary_count": len(summary_df), "trace": trace_audit,
        "external_comparators": external_audit, "visnet": visnet_audit,
        "verification_limits": [
            "External comparator raw predictions and full run_identity files are not included; external metric verification is reaggregation of the recorded per-seed scores.",
            "ViSNet CSV hashes and metadata are verified; its raw prediction arrays are not included, so its scores are not recalculated from predictions.",
            "Matching feature-completion hashes link external prediction and stress records; they do not independently recompute the external features.",
        ],
    }
    return seed_df, summary_df, audit


def write_outputs(seed_df, summary_df, audit_dict):
    """Write the four reproducibility outputs beside this module; return paths."""
    _require(list(seed_df.columns) == SEED_COLUMNS, "unexpected per-seed output columns")
    _require(list(summary_df.columns) == SUMMARY_COLUMNS, "unexpected summary output columns")
    _require(audit_dict.get("status") == "passed", "cannot write unverified outputs")
    sizes = []
    for (method, family), group in summary_df.groupby(["method", "family"], sort=False):
        for field in ("n_features", "n_parameters", "n_seeds", "provenance"):
            _require(group[field].nunique(dropna=False) == 1, "model-size metadata varies across targets: " + method + "/" + family)
        first = group.iloc[0]
        sizes.append({"method": method, "family": family,
            "n_features": first["n_features"], "n_parameters": first["n_parameters"],
            "n_targets": int(group["target"].nunique()), "n_seeds": first["n_seeds"],
            "provenance": first["provenance"]})
    size_df = pd.DataFrame(sizes)
    for column in ("n_features", "n_parameters", "n_targets", "n_seeds"):
        size_df[column] = size_df[column].astype("Int64")
    paths = {"seed_metrics": OUTPUT_DIR / "prediction_metrics_by_seed.csv",
             "summary": OUTPUT_DIR / "prediction_summary.csv",
             "model_sizes": OUTPUT_DIR / "comparison_model_sizes.csv",
             "verification": OUTPUT_DIR / "comparison_verification.json"}
    for frame, key in ((seed_df, "seed_metrics"), (summary_df, "summary"), (size_df, "model_sizes")):
        frame.to_csv(paths[key], index=False, encoding="utf-8", float_format="%.17g", na_rep="")
    paths["verification"].write_text(json.dumps(audit_dict, ensure_ascii=False, indent=2,
                                               allow_nan=False) + "\n", encoding="utf-8")
    return paths


if __name__ == "__main__":
    seed_metrics, metric_summary, record_audit = reproduce_metrics()
    written = write_outputs(seed_metrics, metric_summary, record_audit)
    print(json.dumps({"status": record_audit["status"],
                      "evaluation_counts": record_audit["evaluation_counts"],
                      "summary_count": record_audit["summary_count"],
                      "outputs": {key: str(path) for key, path in written.items()}},
                     ensure_ascii=False, indent=2))
