"""現行入力の不一致拒否と、実在分子の保存・履歴対応を検査する。"""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import shutil

import pytest

from gima3d import historical
from gima3d import input_validation as native
from gima3d.reference import expected_source_results, PAPER_SCHEMA_HASH
from gima3d_fixed.checkpoint import RecordStore
from gima3d_fixed.common_input import digest
from gima3d_fixed.molecule import Molecule
from gima3d_fixed.pipeline import protocol_identity

REPO = Path(__file__).resolve().parents[1]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def snapshot(root):
    return {str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def metadata_only(tmp_path):
    """本物の保存metadataを使うが、科学的全件成功を模擬するものではない。"""
    root = tmp_path / "input"
    root.mkdir()
    for name in native.METADATA_FILES:
        source = REPO / "provenance/historical/frozen" / name
        shutil.copyfile(source, root / name)
    shutil.copyfile(REPO / "artifacts/frozen/descriptor_schema.json", root / "descriptor_schema.json")
    write(root / "protocol.json", protocol_identity("paper"))
    summary = json.loads((root / "validation_summary.json").read_text())
    summary.update(expected_source_results())
    write(root / "validation_summary.json", summary)
    return root


def test_metadata_alone_cannot_pass_full_input_verification(metadata_only):
    before = snapshot(metadata_only)
    with pytest.raises(FileNotFoundError, match="features_raw_float64"):
        native.verify_native_input(metadata_only, REPO)
    assert snapshot(metadata_only) == before


def test_unfinished_report_is_rejected(metadata_only):
    path = metadata_only / "validation_summary.json"
    value = json.loads(path.read_text()); value["status"] = "running"; write(path, value)
    with pytest.raises(ValueError, match="全件検証"):
        native.verify_native_input(metadata_only, REPO)


def test_changed_runtime_is_rejected(metadata_only):
    path = metadata_only / "protocol.json"
    value = json.loads(path.read_text()); value["environment"]["python"] = "3.12.0"; write(path, value)
    with pytest.raises(ValueError, match="実行環境"):
        native.verify_native_input(metadata_only, REPO)


def test_changed_scaler_is_rejected(metadata_only):
    path = metadata_only / "descriptor_schema.json"
    value = json.loads(path.read_text()); value["mean"][0] += 1.; write(path, value)
    with pytest.raises(ValueError, match="schemaのhash"):
        native.verify_native_input(metadata_only, REPO)


def test_smoke_report_cannot_pass_paper_gate(metadata_only):
    path = metadata_only / "validation_summary.json"
    value = json.loads(path.read_text()); value["mode"] = "smoke"; write(path, value)
    with pytest.raises(ValueError, match="全件検証"):
        native.verify_native_input(metadata_only, REPO)


@pytest.fixture
def saved_molecules(tmp_path):
    fixtures = json.loads((REPO / "examples/fixtures/qm9_small.json").read_text())["molecules"]
    root = tmp_path / "native_small"
    ids = [row["gdb_id"] for row in fixtures]
    context = {"purpose": "real_molecule_storage_test", "execution_ids": ids}
    with RecordStore(root / "checkpoints", tmp_path / "scratch", "inputs", context, ids) as records:
        for row in fixtures:
            molecule = Molecule.from_dict(row["molecule"])
            records.put(molecule.gdb_id, {"molecule": molecule.to_dict()})
    return root, context, ids


def test_native_recordstore_reads_all_real_molecules_without_writing(saved_molecules):
    root, context, ids = saved_molecules
    before = snapshot(root)
    files = {}
    rows = list(native._checkpoint_rows(root, "inputs", context, ids, files))
    assert [gid for gid, _ in rows] == ids
    for gid, payload in rows:
        assert Molecule.from_dict(payload["molecule"]).gdb_id == gid
    assert len(files) == 2
    assert snapshot(root) == before


def test_native_checkpoint_detects_corruption(saved_molecules):
    root, context, ids = saved_molecules
    path = root / "checkpoints/inputs/chunk_000000.json.gz"
    payload = json.loads(gzip.decompress(path.read_bytes()))
    payload["records"][0]["payload"]["molecule"]["xyz"][0][0] += 0.1
    path.write_bytes(gzip.compress(json.dumps(payload).encode(), mtime=0))
    with pytest.raises(ValueError, match="SHA256"):
        list(native._checkpoint_rows(root, "inputs", context, ids, {}))


def test_native_checkpoint_refuses_another_schema(saved_molecules):
    root, context, ids = saved_molecules
    path = root / "checkpoints/inputs/manifest.json"
    payload = json.loads(path.read_text()); payload["schema"] = "unknown_schema"; write(path, payload)
    with pytest.raises(ValueError, match="形式"):
        list(native._checkpoint_rows(root, "inputs", context, ids, {}))


def test_historical_schema_migration_preserves_numerical_content():
    source = json.loads((REPO / "provenance/historical/frozen/descriptor_schema.json").read_text())
    before = deepcopy(source)
    new = historical.migrate_descriptor_schema(source, REPO)
    assert source == before
    assert new["schema_hash"] == PAPER_SCHEMA_HASH
    for key in ("basis", "names", "mean", "scale", "known_vocabulary", "training_raw_identity"):
        assert new[key] == source[key]


def test_historical_schema_migration_checks_source_integrity():
    source = json.loads((REPO / "provenance/historical/frozen/descriptor_schema.json").read_text())
    source["mean"][0] += 1.
    with pytest.raises(ValueError, match="移行元schema"):
        historical.migrate_descriptor_schema(source, REPO)


def test_current_molecules_project_to_exact_historical_identity():
    current = json.loads((REPO / "examples/fixtures/qm9_small.json").read_text())["molecules"]
    old = {row["gdb_id"]: row for row in json.loads((REPO / "provenance/historical/fixtures/qm9_small.json").read_text())["molecules"]}
    versions = historical.identity_versions(REPO)
    for row in current:
        molecule = Molecule.from_dict(row["molecule"])
        expected = old[row["gdb_id"]]["molecule"]["input_hash"]
        assert historical.historical_molecule_identity(row["molecule"], versions) == expected
        assert molecule.input_hash != expected
        assert row["expected_raw_features"] == old[row["gdb_id"]]["expected_raw_features"]


def test_historical_source_is_temporary_and_checked():
    with historical.historical_source_directory(REPO) as source:
        path = source
        assert source.is_dir()
        assert len(list(source.rglob("common_input.py"))) == 1
    assert not path.exists()


def test_historical_validator_remains_readonly_and_rejects_missing_input(tmp_path):
    before = snapshot(tmp_path)
    with pytest.raises(FileNotFoundError):
        historical.verify_historical_input(tmp_path, REPO)
    assert snapshot(tmp_path) == before
