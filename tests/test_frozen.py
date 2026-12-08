"""Read-only and archive-integrity tests for the native-input wrappers.

The full scientific verifier has independent coverage in
``test_native_input_and_history.py``. Here its successful receipt is mocked only
for wrapper I/O tests on four molecules. No expected scientific constants are
relaxed, and these fixtures do not claim a full 10,000-molecule verification.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

from gima3d import cli, frozen, input_validation as native
from gima3d_fixed import pipeline, public_data
from gima3d_fixed.checkpoint import RecordStore
from gima3d_fixed.common_input import digest


REPOSITORY = Path(__file__).resolve().parents[1]


def _snapshot(path):
    return {str(p.relative_to(path)): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in path.rglob("*") if p.is_file()}


@pytest.fixture
def small_native_input(tmp_path, monkeypatch):
    """Mock the scientific gate; exercise real files, checkpoint and ZIP I/O."""
    root = tmp_path / "native_input"
    root.mkdir()
    fixtures = json.loads((REPOSITORY / "examples/fixtures/qm9_small.json").read_text(encoding="utf-8"))
    molecules = fixtures["molecules"]
    ids = [row["gdb_id"] for row in molecules]
    for name in native.METADATA_FILES:
        content = {"purpose": "wrapper I/O fixture only", "execution_gdb_ids": ids}
        (root / name).write_text(json.dumps(content), encoding="utf-8")
    context = {"purpose": "small I/O test fixture", "execution_ids": ids}
    with RecordStore(root / "checkpoints", tmp_path / "scratch", "inputs", context, ids) as records:
        for row in molecules:
            records.put(row["gdb_id"], {"molecule": row["molecule"]})
    np.save(root / native.MATRIX_FILE, np.arange(len(ids), dtype=np.float64).reshape(-1, 1))
    hashes = {str(path.relative_to(root)): frozen._sha256(path)
              for path in sorted(root.rglob("*")) if path.is_file()}
    receipt = {"status": "verified", "input_dir": str(root), "n_files": len(hashes),
               "matrix_shape": [len(ids), 1], "matrix_sha256": hashes[native.MATRIX_FILE],
               "ordered_molecule_identity_sha256": digest([[row["gdb_id"], row["molecule"]["input_hash"]]
                                                            for row in molecules]),
               "source_results": {"test_fixture_only": True}, "files_sha256": hashes}
    calls = []

    def verified_fixture(input_dir, repository_root=None):
        calls.append((Path(input_dir), repository_root))
        assert Path(input_dir) == root
        return deepcopy(receipt)

    # Mock only this boundary; export must still write and rehash the real ZIP.
    monkeypatch.setattr(native, "verify_native_input", verified_fixture)
    return root, receipt, calls


def test_missing_directory_reports_error_without_writing(tmp_path):
    source = tmp_path / "missing_input"
    with pytest.raises(FileNotFoundError, match="does not exist"):
        frozen.verify_input(source, REPOSITORY)
    assert not source.exists()


def test_incomplete_input_propagates_native_error_without_writing(tmp_path):
    source = tmp_path / "incomplete_input"
    source.mkdir()
    before = _snapshot(source)
    # This rejection uses the actual native verifier, not the wrapper fixture.
    with pytest.raises(FileNotFoundError, match="validation_summary.json"):
        frozen.verify_input(source, REPOSITORY)
    assert _snapshot(source) == before


def test_verify_and_export_preserve_source_and_validate_zip(small_native_input, tmp_path):
    source, receipt, calls = small_native_input
    before = _snapshot(source)
    report = frozen.verify_input(source, REPOSITORY)
    assert report == receipt
    assert report["matrix_shape"] == [4, 1]
    assert report["n_files"] == 10
    assert calls == [(source.resolve(), REPOSITORY)]
    assert _snapshot(source) == before
    output = tmp_path / "export" / "input.zip"
    exported = frozen.export_input(source, output, REPOSITORY)
    assert exported["status"] == "exported"
    assert exported["matrix_shape"] == [4, 1]
    assert exported["n_input_files"] == 10
    assert exported["zip_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    assert exported["size_bytes"] == output.stat().st_size
    assert calls == [(source.resolve(), REPOSITORY)] * 2
    with zipfile.ZipFile(output) as archive:
        manifest = json.loads(archive.read("MANIFEST_SHA256.json"))
        assert manifest["schema"] == "gima3d_native_input_export_v2"
        assert manifest["source_results"] == report["source_results"]
        assert manifest["matrix_shape"] == report["matrix_shape"]
        assert manifest["ordered_molecule_identity_sha256"] == report["ordered_molecule_identity_sha256"]
        assert set(archive.namelist()) == set(report["files_sha256"]) | {"MANIFEST_SHA256.json"}
        assert manifest["files_sha256"] == report["files_sha256"]
        for name, expected in manifest["files_sha256"].items():
            payload = archive.read(name)
            assert payload == (source / name).read_bytes()
            assert hashlib.sha256(payload).hexdigest() == expected
    assert list(output.parent.iterdir()) == [output]
    assert _snapshot(source) == before


def test_export_stops_when_native_verification_fails(tmp_path, monkeypatch):
    source = tmp_path / "input"
    source.mkdir()
    (source / "keep.bin").write_bytes(b"unaltered")
    before = _snapshot(source)
    output = tmp_path / "export" / "input.zip"
    calls = []

    def reject(input_dir, repository_root=None):
        calls.append((input_dir, repository_root))
        raise ValueError("native verification rejected test input")

    monkeypatch.setattr(native, "verify_native_input", reject)
    with pytest.raises(ValueError, match="native verification rejected"):
        frozen.export_input(source, output, REPOSITORY)
    assert calls == [(source.resolve(), REPOSITORY)]
    assert not output.parent.exists()
    assert _snapshot(source) == before


def test_export_rejects_input_changed_after_verification(small_native_input, tmp_path, monkeypatch):
    source, receipt, _ = small_native_input
    matrix = source / native.MATRIX_FILE
    changed_snapshot = []

    def change_after_verification(input_dir, repository_root=None):
        # Simulate another process changing input after the verifier read it.
        data = bytearray(matrix.read_bytes())
        data[-1] ^= 1
        matrix.write_bytes(data)
        changed_snapshot.append(_snapshot(source))
        return deepcopy(receipt)

    monkeypatch.setattr(native, "verify_native_input", change_after_verification)
    output = tmp_path / "export" / "input.zip"
    with pytest.raises(ValueError, match="Input changed during export"):
        frozen.export_input(source, output, REPOSITORY)
    assert not output.exists()
    assert list(output.parent.iterdir()) == []
    assert _snapshot(source) == changed_snapshot[0]


def test_export_does_not_overwrite_an_existing_file(tmp_path):
    output = tmp_path / "already_exists.zip"
    output.write_bytes(b"keep this file")
    with pytest.raises(FileExistsError):
        frozen.export_input(tmp_path / "input", output, REPOSITORY)
    assert output.read_bytes() == b"keep this file"


@pytest.mark.parametrize("relative", [".", "output.zip", "nested/output.zip"])
def test_export_destination_must_not_modify_the_source(tmp_path, relative):
    source = tmp_path / "input"
    source.mkdir()
    with pytest.raises(ValueError, match="outside"):
        frozen.export_input(source, source / relative, REPOSITORY)
    assert list(source.iterdir()) == []


def test_rebuild_preserves_an_existing_output(tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    (output / "keep.txt").write_text("keep", encoding="utf-8")
    before = _snapshot(output)
    with pytest.raises(FileExistsError):
        frozen.rebuild_input(tmp_path / "qm9.tar.bz2", output, tmp_path / "scratch", REPOSITORY)
    assert _snapshot(output) == before


@pytest.mark.parametrize("relation", ["same", "scratch_in_output", "output_in_scratch"])
def test_rebuild_requires_independent_scratch_and_output(tmp_path, relation):
    output = tmp_path / "output"
    scratch = {"same": output, "scratch_in_output": output / "scratch",
               "output_in_scratch": tmp_path}[relation]
    before = _snapshot(tmp_path)
    with pytest.raises(ValueError, match="independent"):
        frozen.rebuild_input(tmp_path / "qm9.tar.bz2", output, scratch, REPOSITORY)
    assert _snapshot(tmp_path) == before
    assert not output.exists()


@pytest.mark.parametrize("failed_gate", ["dependencies", "source"])
def test_rebuild_checks_current_environment_and_source_before_computation(tmp_path, monkeypatch, failed_gate):
    calls = []

    def doctor():
        calls.append("dependencies")
        return {"status": "failed" if failed_gate == "dependencies" else "passed"}

    def verify_source(repo):
        assert repo == REPOSITORY
        calls.append("source")
        return {"status": "failed" if failed_gate == "source" else "passed"}

    def forbidden(*args, **kwargs):
        pytest.fail("Rebuild performed expensive work before passing the gates")

    monkeypatch.setattr(cli, "doctor", doctor)
    # Source-manifest validation itself is separate; this test checks gating.
    monkeypatch.setattr(cli, "verify_source", verify_source)
    monkeypatch.setattr(public_data, "obtain_archive", forbidden)
    monkeypatch.setattr(pipeline, "run", forbidden)
    output = tmp_path / "output"
    scratch = tmp_path / "scratch"
    with pytest.raises(RuntimeError, match="source or recorded numerical dependencies"):
        frozen.rebuild_input(tmp_path / "qm9.tar.bz2", output, scratch, REPOSITORY)
    assert calls == (["dependencies"] if failed_gate == "dependencies" else ["dependencies", "source"])
    assert not output.exists()
    assert not scratch.exists()


def test_rebuild_runs_full_paper_refit_then_verifies_actual_run_directory(tmp_path, monkeypatch):
    """Check the rebuild orchestration, with expensive scientific work mocked."""
    output = tmp_path / "output"
    scratch = tmp_path / "scratch"
    archive = tmp_path / "qm9.tar.bz2"
    verified_archive = tmp_path / "checked_qm9.tar.bz2"
    run_dir = output / "unit-test-native-run"
    calls = []

    def doctor():
        calls.append("dependencies")
        return {"status": "passed"}

    def verify_source(repo):
        assert repo == REPOSITORY
        calls.append("source")
        return {"status": "passed"}

    def obtain_archive(destination, archive):
        calls.append("archive")
        assert destination == scratch / "archive_check"
        assert archive == tmp_path / "qm9.tar.bz2"
        return verified_archive

    def run(output_root, scratch_root, *, mode, archive):
        calls.append("paper_refit_and_validation")
        assert (output_root, scratch_root, mode, archive) == (output, scratch, "paper", verified_archive)
        run_dir.mkdir(parents=True)
        return {"n_validated": 10000}, run_dir

    def verified(input_dir, repository_root=None):
        calls.append("native_verification")
        assert input_dir == run_dir
        assert repository_root == REPOSITORY
        return {"matrix_sha256": "unit-test-result-digest"}

    monkeypatch.setattr(cli, "doctor", doctor)
    monkeypatch.setattr(cli, "verify_source", verify_source)
    monkeypatch.setattr(public_data, "obtain_archive", obtain_archive)
    monkeypatch.setattr(pipeline, "run", run)
    monkeypatch.setattr(frozen, "verify_input", verified)
    report = frozen.rebuild_input(archive, output, scratch, REPOSITORY)
    assert calls == ["dependencies", "source", "archive", "paper_refit_and_validation", "native_verification"]
    assert report == {"status": "verified", "operation": "rebuild_native_gima_input_with_full_refit_and_validation",
                      "run_dir": str(run_dir), "descriptor_refitted": True, "geometric_validation_rerun": True,
                      "n_molecules_completed": 10000, "matrix_sha256": "unit-test-result-digest"}
