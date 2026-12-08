"""現行GIMA形式の全件入力を、読み取り専用で厳密に照合する。"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import sys

from .reference import (MATRIX_SHAPE, PAPER_SCHEMA_HASH, PAPER_MATRIX_SHA256,
                        DATASET_HASH, TARGETS_HASH, HISTORICAL_MOLECULES_SHA256,
                        N_VALIDATION_CHECKS, GROUP_COUNTS, CORE_VERSIONS,
                        expected_source_results)

METADATA_FILES = ("validation_summary.json", "protocol.json", "dataset.json",
                  "descriptor_schema.json", "basis.json", "targets.json", "input_summary.json")
MATRIX_FILE = "features_raw_float64.npy"


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _regular(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError("入力の通常ファイルがありません: " + str(path))
    return path


def _read(path):
    return json.loads(_regular(path).read_bytes())


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _checkpoint_manifest(root, namespace, context, ids):
    from gima3d_fixed.checkpoint import VERSION
    relative = Path("checkpoints") / namespace / "manifest.json"
    manifest = _read(root / relative)
    fields = {"schema", "namespace", "context", "context_sha256", "gdb_ids",
              "chunk_size", "identity_sha256"}
    _require(isinstance(manifest, dict) and set(manifest) == fields,
             "checkpoint manifestの項目が現行形式と一致しません。")
    _require(manifest["schema"] == VERSION and manifest["namespace"] == namespace
             and manifest["context"] == context and manifest["gdb_ids"] == ids
             and manifest["chunk_size"] == 100,
             "checkpointの形式、対象分子、実行条件が一致しません。")
    _require(manifest["context_sha256"] == _digest(context)
             and manifest["identity_sha256"] == _digest({k: v for k, v in manifest.items() if k != "identity_sha256"}),
             "checkpoint manifestのSHA256が一致しません。")
    return manifest, relative


def _checkpoint_rows(root, namespace, context, ids, files):
    """全チャンクを1件ずつ検査する。SQLiteや一時ファイルは作成しない。"""
    manifest, relative = _checkpoint_manifest(root, namespace, context, ids)
    files[str(relative)] = _sha(root / relative)
    folder = root / relative.parent
    expected_names = {f"chunk_{i:06d}.json.gz" for i in range((len(ids) + 99) // 100)}
    _require({p.name for p in folder.glob("chunk_*.json.gz")} == expected_names,
             "checkpointのチャンク件数またはファイル名が一致しません。")
    for index, start in enumerate(range(0, len(ids), 100)):
        chunk_ids = ids[start:start + 100]
        name = relative.parent / f"chunk_{index:06d}.json.gz"
        path = _regular(root / name)
        data = path.read_bytes()
        files[str(name)] = hashlib.sha256(data).hexdigest()
        value = json.loads(gzip.decompress(data))
        fields = {"schema", "namespace", "context_sha256", "identity_sha256", "chunk_id",
                  "expected_gdb_ids", "gdb_ids", "records", "payload_sha256"}
        _require(isinstance(value, dict) and set(value) == fields and isinstance(value["records"], list),
                 "checkpointチャンクの項目が現行形式と一致しません。")
        _require(value["payload_sha256"] == _digest({k: v for k, v in value.items() if k != "payload_sha256"})
                 and all(value[k] == manifest[k] for k in ("schema", "namespace", "context_sha256", "identity_sha256"))
                 and value["chunk_id"] == index and value["expected_gdb_ids"] == chunk_ids
                 and value["gdb_ids"] == chunk_ids,
                 "checkpointチャンクの対象・順序・SHA256が一致しません。")
        records = value["records"]
        _require(len(records) == len(chunk_ids), "checkpoint内の分子数が不足しています。")
        for gid, row in zip(chunk_ids, records):
            _require(isinstance(row, dict) and set(row) == {"gdb_id", "sha256", "payload"}
                     and row["gdb_id"] == gid and isinstance(row["payload"], dict)
                     and row["sha256"] == _digest(row["payload"]),
                     "checkpointの分子行またはSHA256が一致しません。")
            yield gid, row["payload"]


def verify_native_input(input_dir, repository_root=None):
    """現行版で完了した固定10,000分子の入力を検査し、照合記録を返す。

    計算環境・ソース・数値の固定条件を検査する。過去の分子識別規則への
    投影も照合し、名前が変わっても元論文と同じ座標・化学ラベルであることを
    確認する。幾何検証チャンクがある場合は全行を追加検査する。
    """
    import numpy as np
    from gima3d_fixed.common_input import digest
    from gima3d_fixed.dataset_policy import make_dataset_spec
    from gima3d_fixed.descriptor import FrozenDescriptor
    from gima3d_fixed.molecule import Molecule
    from gima3d_fixed.pipeline import protocol_identity
    from gima3d_fixed.public_data import TARGETS
    from .historical import identity_versions, historical_molecule_identity

    root = Path(input_dir).expanduser().resolve()
    _require(root.is_dir(), "入力ディレクトリがありません。")
    metadata = {name.removesuffix(".json"): _read(root / name) for name in METADATA_FILES}
    files = {name: _sha(root / name) for name in METADATA_FILES}
    summary = metadata["validation_summary"]
    _require(summary.get("status") == "passed" and summary.get("mode") == "paper"
             and summary.get("all_fixed_10000_validated") is True
             and summary.get("n_expected") == MATRIX_SHAPE[0]
             and summary.get("n_validated") == MATRIX_SHAPE[0]
             and summary.get("n_features") == MATRIX_SHAPE[1]
             and summary.get("n_checks") == N_VALIDATION_CHECKS,
             "現行版の固定10,000分子・2,756列の全件検証が完了していません。")
    _require((3, 12) <= sys.version_info[:2] < (3, 14), "対応するPythonは3.12または3.13です。")
    protocol = metadata["protocol"]
    expected_protocol = protocol_identity("paper")
    _require(all(expected_protocol["environment"].get(k) == v for k, v in CORE_VERSIONS.items()),
             "数値ライブラリの版が論文入力の固定条件と異なります。")
    _require(protocol == expected_protocol, "入力protocolと現在のソース・実行環境が一致しません。")
    expected = expected_source_results()
    _require(all(summary.get(k) == v for k, v in expected.items())
             and digest(protocol) == expected["protocol_hash"],
             "検証報告のprotocol・schema・データ・行列の識別値が一致しません。")
    _require(summary.get("group_counts") == GROUP_COUNTS and summary.get("n_mirror_odd_columns") == 100,
             "群別列数または鏡映奇成分数が論文の固定条件と異なります。")

    spec = make_dataset_spec()
    dataset = metadata["dataset"]
    ids = spec["gdb_ids"]
    train = spec["splits_by_gdb_id"]["train"]
    calibration = train[:1500]
    _require(spec["dataset_spec_sha256"] == DATASET_HASH and all(dataset.get(k) == v for k, v in spec.items())
             and dataset.get("execution_mode") == "paper" and dataset.get("execution_gdb_ids") == ids
             and dataset.get("fit_training_ids") == train and dataset.get("calibration_ids") == calibration
             and dataset.get("smoke_is_not_paper") is False,
             "分子集合、分割、fit対象、行順が論文の固定条件と異なります。")
    schema = metadata["descriptor_schema"]
    descriptor = FrozenDescriptor.from_dict(schema)
    _require(descriptor.schema_hash == PAPER_SCHEMA_HASH and descriptor.dataset_hash == DATASET_HASH
             and list(descriptor.train_ids) == train and list(descriptor.calibration_ids) == calibration
             and schema.get("targets_used") is False,
             "固定列定義または訓練集合だけのfit条件が一致しません。")
    _require({g: len(columns) for g, columns in descriptor.groups.items()} == GROUP_COUNTS,
             "schemaの群別列数が論文の固定条件と異なります。")
    basis = metadata["basis"]
    basis_payload = {k: v for k, v in basis.items() if k != "artifact_sha256"}
    _require(basis.get("artifact_sha256") == digest(basis_payload) and basis.get("basis") == descriptor.basis
             and digest(basis["basis"]) == descriptor.basis_hash,
             "基底の数値またはSHA256が一致しません。")
    targets = metadata["targets"]
    target_payload = {k: v for k, v in targets.items() if k != "sha256"}
    _require(targets.get("sha256") == digest(target_payload) == TARGETS_HASH
             and targets.get("gdb_ids") == ids and targets.get("target_names") == list(TARGETS),
             "物性値または行順の識別情報が一致しません。")
    y = np.asarray(targets["Y"], dtype=np.float64)
    _require(y.shape == (10000, 15) and np.isfinite(y).all(), "物性配列の形・有限性が不正です。")
    inputs_summary = metadata["input_summary"]
    _require(inputs_summary.get("status") == "passed" and inputs_summary.get("n_molecules") == len(ids)
             and inputs_summary.get("unresolved") == 0 and inputs_summary.get("official_excluded_overlap") == 0
             and inputs_summary.get("all_coordinates_preserved") is True,
             "共通入力の全件検証が完了していません。")
    matrix_path = _regular(root / MATRIX_FILE)
    files[MATRIX_FILE] = _sha(matrix_path)
    _require(files[MATRIX_FILE] == PAPER_MATRIX_SHA256, "特徴行列のSHA256が論文の値と一致しません。")
    matrix = np.load(matrix_path, mmap_mode="r", allow_pickle=False)
    _require(matrix.shape == MATRIX_SHAPE and matrix.dtype == np.dtype("<f8"),
             "特徴行列の形またはdtypeが一致しません。")
    for start in range(0, len(matrix), 512):
        _require(np.isfinite(matrix[start:start + 512]).all(), "特徴行列に非有限値があります。")
    del matrix

    context = {"protocol_hash": expected["protocol_hash"], "dataset_hash": DATASET_HASH,
               "mode": "paper", "execution_ids": ids}
    versions = identity_versions(repository_root)
    current_hashes = []
    historical_hashes = []
    n_multi = 0
    input_hash_by_id = {}
    for gid, payload in _checkpoint_rows(root, "inputs", context, ids, files):
        _require(set(payload) == {"record_hash", "molecule", "audit"}
                 and isinstance(payload["record_hash"], str) and len(payload["record_hash"]) == 64
                 and all(c in "0123456789abcdef" for c in payload["record_hash"])
                 and isinstance(payload["audit"], dict),
                 "共通入力payloadの形式が異なります。")
        molecule = Molecule.from_dict(payload["molecule"])
        _require(molecule.gdb_id == gid and payload["audit"].get("gdb_id") == gid
                 and payload["audit"].get("input_hash") == molecule.input_hash
                 and payload["audit"].get("member_input_hashes") == sorted(s.input_hash for s in molecule.members),
                 "共通入力と割当の監査記録が一致しません。")
        n_multi += int(len(molecule.members) > 1)
        input_hash_by_id[gid] = molecule.input_hash
        current_hashes.append([gid, molecule.input_hash])
        historical_hashes.append([gid, historical_molecule_identity(payload["molecule"], versions)])
    _require(len(current_hashes) == len(ids)
             and digest(historical_hashes) == HISTORICAL_MOLECULES_SHA256,
             "分子の座標・化学ラベル・順序が論文の固定入力と一致しません。")
    _require(inputs_summary.get("n_mapping_ensembles") == n_multi,
             "複数割当を持つ分子数が共通入力集計と一致しません。")
    expected_basis_context = {"protocol_hash": expected["protocol_hash"], "calibration_ids": calibration,
                              "input_hashes": [input_hash_by_id[gid] for gid in calibration]}
    _require(basis.get("context") == expected_basis_context, "基底較正分子の識別情報が一致しません。")

    validation_folder = root / "checkpoints/validation"
    validation_records_checked = validation_folder.exists()
    if validation_records_checked:
        from gima3d_fixed.validation import VERSION as VALIDATION_VERSION
        validation_context = {**context, "schema_hash": PAPER_SCHEMA_HASH}
        checks = 0
        for gid, row in _checkpoint_rows(root, "validation", validation_context, ids, files):
            count = row.get("n_checks")
            _require(row.get("status") == "passed" and row.get("version") == VALIDATION_VERSION
                     and row.get("gdb_id") == gid and row.get("input_hash") == input_hash_by_id[gid]
                     and row.get("schema_hash") == PAPER_SCHEMA_HASH
                     and isinstance(count, int) and not isinstance(count, bool) and count > 0
                     and row.get("n_passed") == count and row.get("n_failed") == 0
                     and row.get("failures") == [] and len(row.get("checks", [])) == count
                     and all(item.get("passed") is True for item in row["checks"]),
                     "分子ごとの幾何検証記録が入力・schema・合格条件と一致しません。")
            checks += count
        _require(checks == N_VALIDATION_CHECKS, "分子ごとの検証件数と全体集計が一致しません。")
    # 検査中に別の処理が書き換えたメタデータも合格にしない。
    _require(all(_sha(root / name) == files[name] for name in METADATA_FILES),
             "検査中に入力メタデータが変化しました。")
    return {"status": "verified", "input_dir": str(root), "n_files": len(files),
            "matrix_shape": list(MATRIX_SHAPE), "matrix_sha256": PAPER_MATRIX_SHA256,
            "ordered_molecule_identity_sha256": digest(current_hashes),
            "historical_molecule_equivalence_sha256": digest(historical_hashes),
            "source_results": expected, "files_sha256": files,
            "geometric_validation_records_checked": validation_records_checked,
            "scope": "現行GIMA全件入力の完全性と論文数値の照合。計算・学習の再実行は含みません。"}
